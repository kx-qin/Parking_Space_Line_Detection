import torch
import numpy as np
import shutil
import os
import cv2
import time
import argparse
import json
from tqdm.autonotebook import tqdm
from math import atan2, degrees, sqrt
from collections import defaultdict
import matplotlib.pyplot as plt

# ======== 导入模型 ========
try:
    from model import TwinLite as net
except ImportError as e:
    pass

# ======== 全局参数配置 ========
DEFAULT_BOTTOM_RATIO = 1.0  # 默认底部椭圆半径比例
DEFAULT_TOP_RATIO = 0.5  # 默认顶部椭圆半径比例
MIN_AREA = 30  # 最小区域面积阈值
GREEN_DILATE_K = 3  # 绿色掩码膨胀核大小
OVERLAP_FRAC_THRESH = 0.005  # 重叠分数阈值

# 椭圆区域参数
ellipse_width_ratio = 1.0  # 椭圆宽度比例
# 将高度比例按照符合cv的定义进行转换
ellipse_top_height_ratio = DEFAULT_BOTTOM_RATIO  # 椭圆顶部高度比例
ellipse_bottom_height_ratio = DEFAULT_TOP_RATIO  # 椭圆底部高度比例


def convert_numpy_to_python(obj):
    """
    递归地将NumPy数据类型转换为Python原生类型

    参数:
        obj: 需要转换的对象

    返回:
        Python原生类型的对象
    """
    if isinstance(obj, (np.integer, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64,
                        np.uint8, np.uint16, np.uint32, np.uint64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_python(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_python(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_to_python(item) for item in obj)
    else:
        return obj


class LaneDetector:
    """第一阶段：车道线/车位线检测"""

    def __init__(self, model_path='pretrained/best.pth'):
        """初始化车道线检测器"""
        self.model = None
        if torch.cuda.is_available():
            try:
                self.model = net.TwinLiteNet()
                self.model = torch.nn.DataParallel(self.model)
                self.model = self.model.cuda()
                self.model.load_state_dict(torch.load(model_path))
                self.model.eval()
            except Exception as e:
                self.model = None

    def run(self, img):
        """
        模型推理

        参数:
            img: 输入图像 (BGR格式)

        返回:
            车道线分割结果图像
        """
        if self.model is None:
            return self._simple_green_detection(img)

        original_h, original_w = img.shape[:2]  # 保存原始尺寸

        img_resized = cv2.resize(img, (640, 360))
        img_rs = img_resized.copy()

        # 预处理图像
        img_processed = img_resized[:, :, ::-1].transpose(2, 0, 1)
        img_processed = np.ascontiguousarray(img_processed)
        img_processed = torch.from_numpy(img_processed)
        img_processed = torch.unsqueeze(img_processed, 0)
        img_processed = img_processed.cuda().float() / 255.0

        # 模型推理
        with torch.no_grad():
            img_out = self.model(img_processed)

        x0 = img_out[0]
        x1 = img_out[1]

        _, da_predict = torch.max(x0, 1)
        _, ll_predict = torch.max(x1, 1)

        DA = da_predict.byte().cpu().data.numpy()[0] * 255
        LL = ll_predict.byte().cpu().data.numpy()[0] * 255

        lane_mask = LL > 100
        result_img = img_rs.copy()
        result_img[lane_mask] = [0, 255, 0]

        return result_img

    def _simple_green_detection(self, img):
        """
        简单的绿色检测替代方案

        参数:
            img: 输入图像

        返回:
            绿色检测结果图像
        """
        b, g, r = cv2.split(img)
        green_mask = (g > 200) & (r < 100) & (b < 100)
        result_img = img.copy()
        result_img[green_mask] = [0, 255, 0]
        return result_img


class BEVTransformer:
    """第二阶段：鸟瞰图转换"""

    def __init__(self, debug=False):
        """
        初始化BEV转换器

        参数:
            debug: 是否启用调试模式
        """
        self.debug = debug

        # 相机内参矩阵
        self.intrinsics = {
            'front': np.array([[956.155364, 0.000000, 970.736590],
                               [0.000000, 957.903038, 538.558979],
                               [0.000000, 0.000000, 1.000000]]),
            'right_outer': np.array([[907.858100, 0.000000, 960.212157],
                                     [0.000000, 926.502166, 491.257285],
                                     [0.000000, 0.000000, 1.000000]]),
            'left_outer': np.array([[894.237067, 0.000000, 878.793240],
                                    [0.000000, 900.212804, 545.194477],
                                    [0.000000, 0.000000, 1.000000]]),
            'right_down': np.array([[862.220631, 0.000000, 951.776686],
                                    [0.000000, 868.175669, 564.766501],
                                    [0.000000, 0.000000, 1.000000]]),
            'left_down': np.array([[826.710085, 0.000000, 1030.079142],
                                   [0.000000, 827.020236, 597.243439],
                                   [0.000000, 0.000000, 1.000000]])
        }

        # 畸变系数
        self.distortions = {
            'front': np.array([-0.286346, 0.063017, 0.000581, -0.000842, 0.000000]),
            'right_outer': np.array([-0.242676, 0.037963, 0.002504, -0.000330, 0.000000]),
            'left_outer': np.array([-0.272960, 0.051362, 0.000911, 0.004249, 0.000000]),
            'right_down': np.array([-0.242467, 0.036995, -0.001810, -0.001463, 0.000000]),
            'left_down': np.array([-0.233429, 0.036829, -0.001371, -0.000987, 0.000000])
        }

        # 校准参数存储
        self.calibrations = {}

    def load_calibration(self, calibration_file):
        """
        从JSON文件加载校准参数

        参数:
            calibration_file: 校准文件路径

        返回:
            bool: 是否加载成功
        """
        try:
            with open(calibration_file, 'r') as f:
                calib_data = json.load(f)

            camera_name = calib_data['camera_name']

            self.calibrations[camera_name] = {
                'source_points': np.array(calib_data['source_points'], dtype=np.float32),
                'destination_points': np.array(calib_data['destination_points'], dtype=np.float32),
                'perspective_matrix': np.array(calib_data['perspective_matrix'], dtype=np.float32),
                'image_size': tuple(calib_data['image_size']),
                'bev_size': tuple(calib_data['bev_size'])
            }

            return True

        except Exception as e:
            return False

    def create_bev_from_calibration(self, image, camera_name='front'):
        """
        使用已加载的校准参数创建BEV

        参数:
            image: 输入图像
            camera_name: 相机名称

        返回:
            BEV图像或None
        """
        if camera_name not in self.calibrations:
            return None

        calib = self.calibrations[camera_name]

        # 检查图像尺寸是否匹配
        if image.shape[1] != calib['image_size'][0] or image.shape[0] != calib['image_size'][1]:
            image = cv2.resize(image, calib['image_size'])

        # 去畸变
        undistorted = cv2.undistort(image, self.intrinsics[camera_name],
                                    self.distortions[camera_name])

        # 应用透视变换
        bev_image = cv2.warpPerspective(undistorted,
                                        calib['perspective_matrix'],
                                        calib['bev_size'])

        return bev_image

    def create_bev_ipm(self, image, camera_name='front'):
        """
        使用逆透视变换(IPM)创建BEV

        参数:
            image: 输入图像
            camera_name: 相机名称

        返回:
            tuple: (BEV图像, 透视变换矩阵)
        """
        # 去畸变
        undistorted = cv2.undistort(image, self.intrinsics[camera_name],
                                    self.distortions[camera_name])

        height, width = undistorted.shape[:2]

        # 定义源图像中的地面区域
        if camera_name == 'front':
            src_points = np.float32([
                [width * 0.1, height * 0.95],  # 左下近处
                [width * 0.9, height * 0.95],  # 右下近处
                [width * 0.7, height * 0.65],  # 右中远处
                [width * 0.3, height * 0.65]  # 左中远处
            ])
            bev_width = 800
            bev_height = 600
        else:
            src_points = np.float32([
                [width * 0.15, height * 0.9],
                [width * 0.85, height * 0.9],
                [width * 0.75, height * 0.6],
                [width * 0.25, height * 0.6]
            ])
            bev_width = 700
            bev_height = 550

        # 定义BEV中的目标点
        dst_points = np.float32([
            [0, bev_height],  # 左下
            [bev_width, bev_height],  # 右下
            [bev_width, 0],  # 右上
            [0, 0]  # 左上
        ])

        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(src_points, dst_points)

        # 应用透视变换
        bev_image = cv2.warpPerspective(undistorted, M, (bev_width, bev_height))

        return bev_image, M


class OrthogonalCornerDetector:
    """第三阶段：基于正交线交点的角点检测"""

    def __init__(self, cluster_threshold=50, max_corners=2, min_distance=100):
        """
        初始化正交角点检测器

        参数:
            cluster_threshold: 聚类阈值（像素）
            max_corners: 最大角点数量
            min_distance: 角点间最小距离（像素）
        """
        self.cluster_threshold = cluster_threshold
        self.max_corners = max_corners
        self.min_distance = min_distance

    @staticmethod
    def _distance_between_points(p1, p2):
        """计算两点间的欧氏距离"""
        return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    @staticmethod
    def _line_angle(x1, y1, x2, y2):
        """计算直线的角度（0-180度）"""
        dx = x2 - x1
        dy = y2 - y1
        angle = degrees(atan2(dy, dx))
        return angle if angle >= 0 else angle + 180

    @staticmethod
    def _find_intersection(line1, line2):
        """
        计算两条直线的交点

        参数:
            line1: (x1, y1, x2, y2)
            line2: (x3, y3, x4, y4)

        返回:
            交点坐标或None
        """
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2

        # 使用向量叉积计算交点
        a1 = y2 - y1
        b1 = x1 - x2
        c1 = a1 * x1 + b1 * y1

        a2 = y4 - y3
        b2 = x3 - x4
        c2 = a2 * x3 + b2 * y3

        det = a1 * b2 - a2 * b1
        if det == 0:
            return None

        x = (b2 * c1 - b1 * c2) / det
        y = (a1 * c2 - a2 * c1) / det

        return (int(round(x)), int(round(y)))

    def _cluster_points_by_distance(self, points, cluster_threshold):
        """
        聚类相近的点

        参数:
            points: 点列表
            cluster_threshold: 聚类阈值

        返回:
            聚类中心列表
        """
        if not points:
            return []

        # 向量化计算距离矩阵
        points_array = np.array(points, dtype=np.float32)

        # 使用DBSCAN类似的方法进行简单聚类
        clusters = defaultdict(list)
        cluster_id = 0
        assigned = np.full(len(points), -1, dtype=np.int32)

        for i, point in enumerate(points_array):
            if assigned[i] != -1:
                continue

            # 找到所有未分配且距离近的点
            distances = np.sqrt(np.sum((points_array - point) ** 2, axis=1))
            nearby_indices = np.where(distances < cluster_threshold)[0]

            # 分配聚类ID
            for idx in nearby_indices:
                if assigned[idx] == -1:
                    clusters[cluster_id].append(points[idx])
                    assigned[idx] = cluster_id

            cluster_id += 1

        # 计算每个聚类的中心
        cluster_centers = []
        for c_id in clusters:
            points_in_cluster = np.array(clusters[c_id])
            center_x = int(round(float(np.mean(points_in_cluster[:, 0]))))
            center_y = int(round(float(np.mean(points_in_cluster[:, 1]))))
            cluster_centers.append((center_x, center_y))

        return cluster_centers

    def _select_top_corners(self, corners, max_corners=2):
        """
        选择最重要的角点

        参数:
            corners: 角点列表
            max_corners: 最大角点数量

        返回:
            选择的角点列表
        """
        if not corners or max_corners <= 0:
            return []

        if len(corners) <= max_corners:
            if len(corners) == 2:
                # 向量化计算距离
                corners_array = np.array(corners)
                distance = np.sqrt(np.sum((corners_array[0] - corners_array[1]) ** 2))
                if distance < self.min_distance:
                    return [corners[0]]
            return corners

        # 计算所有角点的中心
        corners_array = np.array(corners)
        center = np.mean(corners_array, axis=0)

        # 计算每个角点到中心的距离
        distances = np.sqrt(np.sum((corners_array - center) ** 2, axis=1))

        # 按距离降序排序
        sorted_indices = np.argsort(-distances)

        selected_corners = []
        selected_positions = []

        for idx in sorted_indices:
            if len(selected_corners) >= max_corners:
                break

            corner = corners[idx]
            corner_pos = corners_array[idx]

            # 检查是否与已选择的角点太近
            too_close = False
            if selected_positions:
                # 向量化计算距离
                selected_array = np.array(selected_positions)
                distances_to_selected = np.sqrt(np.sum((selected_array - corner_pos) ** 2, axis=1))
                if np.any(distances_to_selected < self.min_distance):
                    too_close = True

            if not too_close:
                selected_corners.append(corner)
                selected_positions.append(corner_pos)

        # 如果角点数量不足，尝试添加未选择的角点
        if len(selected_corners) < max_corners:
            for idx in sorted_indices:
                if len(selected_corners) >= max_corners:
                    break

                if corners[idx] not in selected_corners:
                    corner = corners[idx]
                    corner_pos = corners_array[idx]

                    # 检查距离
                    too_close = False
                    if selected_positions:
                        selected_array = np.array(selected_positions)
                        distances_to_selected = np.sqrt(np.sum((selected_array - corner_pos) ** 2, axis=1))
                        if np.any(distances_to_selected < self.min_distance):
                            too_close = True

                    if not too_close:
                        selected_corners.append(corner)
                        selected_positions.append(corner_pos)

        return selected_corners

    def detect_orthogonal_corners(self, image):
        """
        检测正交线交点作为角点

        参数:
            image: 输入图像

        返回:
            tuple: (结果图像, 角点数据, 线条图像)
        """
        if image is None:
            h, w = 100, 100
            empty_img = np.zeros((h, w, 3), dtype=np.uint8)
            empty_data = {
                'image_shape': [int(h), int(w)],
                'corners': [],
                'lines': [],
                'orthogonal_pairs': 0,
                'corner_count': 0,
                'max_corners': self.max_corners,
                'min_distance': self.min_distance
            }
            empty_lines_img = empty_img.copy()
            return empty_img, empty_data, empty_lines_img

        result_img = image.copy()
        h, w = image.shape[:2]
        lines_img = image.copy()

        # HSV绿色检测
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([77, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)

        # 形态学操作
        kernel = np.ones((3, 3), np.uint8)
        green_mask = cv2.dilate(green_mask, kernel, iterations=1)
        green_mask = cv2.erode(green_mask, kernel, iterations=1)

        # 边缘检测
        edges = cv2.Canny(green_mask, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=20, maxLineGap=10)

        if lines is None:
            corner_data = {
                'image_shape': [int(h), int(w)],
                'corners': [],
                'lines': [],
                'orthogonal_pairs': 0,
                'corner_count': 0,
                'max_corners': self.max_corners,
                'min_distance': self.min_distance
            }
            return result_img, corner_data, lines_img

        # 提取线段信息
        lines_array = lines[:, 0, :]  # 形状: [n_lines, 4]
        n_lines = lines_array.shape[0]

        # 向量化计算角度
        dx = lines_array[:, 2] - lines_array[:, 0]
        dy = lines_array[:, 3] - lines_array[:, 1]
        angles = np.degrees(np.arctan2(dy, dx))
        angles = np.where(angles >= 0, angles, angles + 180)

        # 存储线段信息
        line_list = []
        for i in range(n_lines):
            x1, y1, x2, y2 = lines_array[i]
            angle = angles[i]
            line_list.append({'coords': (int(x1), int(y1), int(x2), int(y2)), 'angle': float(angle)})
            cv2.line(lines_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)

        # 查找正交线段对
        intersections = []
        orthogonal_pairs = []

        # 使用向量化方法计算角度差
        angle_matrix = np.abs(np.subtract.outer(angles, angles))
        angle_matrix = np.minimum(angle_matrix, 180 - angle_matrix)

        # 找到正交对
        orthogonal_indices = np.where((angle_matrix >= 80) & (angle_matrix <= 100))

        for i, j in zip(orthogonal_indices[0], orthogonal_indices[1]):
            if i >= j:  # 避免重复计算
                continue

            line1 = lines_array[i]
            line2 = lines_array[j]

            intersect = self._find_intersection(line1, line2)
            if intersect and 0 <= intersect[0] <= w and 0 <= intersect[1] <= h:
                intersections.append(intersect)
                orthogonal_pairs.append((tuple(line1), tuple(line2)))

        if not intersections:
            corner_data = {
                'image_shape': [int(h), int(w)],
                'corners': [],
                'lines': line_list,
                'orthogonal_pairs': 0,
                'corner_count': 0,
                'max_corners': self.max_corners,
                'min_distance': self.min_distance
            }
            return result_img, corner_data, lines_img

        # 聚类交点
        cluster_centers = self._cluster_points_by_distance(intersections, self.cluster_threshold)

        # 选择主要角点
        selected_corners = self._select_top_corners(cluster_centers, self.max_corners)

        # 绘制角点
        colors = [(0, 0, 255), (255, 0, 0), (0, 255, 0)]
        radii = [10, 8, 6]

        for i, (x, y) in enumerate(selected_corners):
            color_idx = min(i, 2)
            cv2.circle(result_img, (x, y), radii[color_idx], colors[color_idx], -1)
            cv2.putText(result_img, f'C{i + 1}', (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 构建结果数据
        corner_data = {
            'image_shape': [int(h), int(w)],
            'corners': selected_corners,
            'all_corners': cluster_centers,
            'lines': line_list,
            'orthogonal_pairs': int(len(orthogonal_pairs)),
            'corner_count': int(len(selected_corners)),
            'max_corners': self.max_corners,
            'min_distance': self.min_distance,
            'selection_method': 'distance_to_center_with_min_distance'
        }

        return result_img, corner_data, lines_img


def _precompute_asymmetric_ellipse_mask(H, W):
    """
    预计算不对称椭圆掩码

    参数:
        H: 图像高度
        W: 图像宽度

    返回:
        椭圆掩码图像
    """
    center_x, center_y = W // 2, H // 2
    max_distance = H // 2

    # 创建全白掩码
    full_mask = np.ones((H, W), dtype=np.uint8) * 255

    # 计算椭圆轴长
    top_distance = int(max_distance * ellipse_top_height_ratio)
    bottom_distance = int(max_distance * ellipse_bottom_height_ratio)

    # 绘制上半椭圆
    top_axes = (int(W * ellipse_width_ratio / 2), top_distance)
    cv2.ellipse(full_mask, (center_x, center_y), top_axes, 0, 0, 180, 0, -1)

    # 绘制下半椭圆
    bottom_axes = (int(W * ellipse_width_ratio / 2), bottom_distance)
    cv2.ellipse(full_mask, (center_x, center_y), bottom_axes, 0, 180, 360, 0, -1)

    return full_mask


def _fast_green_detection(green_img, target_size=None):
    """
    快速绿色检测

    参数:
        green_img: 输入图像
        target_size: 目标尺寸 (高度, 宽度)

    返回:
        绿色掩码图像
    """
    if target_size and green_img.shape[:2] != target_size:
        green_img = cv2.resize(green_img, (target_size[1], target_size[0]))

    # 向量化通道分离和条件判断
    b, g, r = cv2.split(green_img)

    # 向量化绿色检测
    green_mask = (g > 200) & (r < 100) & (b < 100)
    green_mask = green_mask.astype(np.uint8) * 255

    # 形态学膨胀
    if GREEN_DILATE_K > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GREEN_DILATE_K, GREEN_DILATE_K))
        green_mask = cv2.dilate(green_mask, k, iterations=1)

    return green_mask


def _fast_white_detection(orig_img):
    """
    快速白色检测

    参数:
        orig_img: 原始图像

    返回:
        白色掩码图像
    """
    # 灰度化
    gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)

    # 向量化白色检测
    white_mask = (gray > 180).astype(np.uint8) * 255

    # 形态学闭操作
    if white_mask.any():
        kernel = np.ones((3, 3), np.uint8)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    return white_mask


def _simple_ellipse_filter(mask, ellipse_mask):
    """
    简化的椭圆过滤

    参数:
        mask: 输入掩码
        ellipse_mask: 椭圆掩码

    返回:
        过滤后的掩码
    """
    ellipse_inner = 255 - ellipse_mask
    filtered_mask = cv2.bitwise_and(mask, mask, mask=ellipse_inner)
    return filtered_mask


def _process_second_stage_simple(orig_img, stage1_result):
    """
    第二阶段处理：融合绿色和白色检测

    参数:
        orig_img: 原始图像
        stage1_result: 第一阶段结果

    返回:
        tuple: (处理结果图像, 是否成功)
    """
    try:
        H, W = orig_img.shape[:2]

        # 调整尺寸
        stage1_fullsize = cv2.resize(stage1_result, (W, H), interpolation=cv2.INTER_NEAREST)

        # 预计算椭圆掩码
        ellipse_mask = _precompute_asymmetric_ellipse_mask(H, W)

        # 快速检测
        green_mask = _fast_green_detection(stage1_fullsize)
        white_mask = _fast_white_detection(orig_img)

        # 连通域分析
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=4)

        # 初始化最终掩码
        final_mask = green_mask.copy()

        # 向量化处理连通域
        if num_labels > 1:
            for lab in range(1, num_labels):
                area = stats[lab, cv2.CC_STAT_AREA]
                if area < MIN_AREA:
                    continue

                # 创建区域掩码
                region_mask = (labels == lab)

                # 计算绿色像素比例
                green_in_region = np.sum(green_mask[region_mask] > 0)
                frac = green_in_region / (area + 1e-9)

                # 如果比例超过阈值，则合并区域
                if frac >= OVERLAP_FRAC_THRESH:
                    final_mask[region_mask] = 255

        # 椭圆过滤
        final_mask = _simple_ellipse_filter(final_mask, ellipse_mask)

        # 生成结果图像
        final_result = orig_img.copy()
        final_result[final_mask > 127] = [0, 255, 0]

        return final_result, True

    except Exception as e:
        return None, False


class CompletePipeline:
    """完整的处理管道"""

    def __init__(self, model_path='pretrained/best.pth',
                 camera_name='front',
                 calibration_file=None,
                 bottom_ratio=None,
                 top_ratio=None,
                 cluster_threshold=50,
                 max_corners=2,
                 min_distance=100):
        """
        初始化完整管道

        参数:
            model_path: 模型路径
            camera_name: 相机名称
            calibration_file: 校准文件路径
            bottom_ratio: 底部椭圆比例
            top_ratio: 顶部椭圆比例
            cluster_threshold: 聚类阈值
            max_corners: 最大角点数
            min_distance: 最小角点距离
        """
        # 设置椭圆参数
        global ellipse_top_height_ratio, ellipse_bottom_height_ratio
        ellipse_top_height_ratio = bottom_ratio if bottom_ratio is not None else DEFAULT_BOTTOM_RATIO
        ellipse_bottom_height_ratio = top_ratio if top_ratio is not None else DEFAULT_TOP_RATIO

        # 初始化组件
        self.lane_detector = LaneDetector(model_path)
        self.bev_transformer = BEVTransformer(debug=False)
        self.corner_detector = OrthogonalCornerDetector(
            cluster_threshold=cluster_threshold,
            max_corners=max_corners,
            min_distance=min_distance
        )

        self.camera_name = camera_name
        self.max_corners = max_corners
        self.min_distance = min_distance

        # 加载校准文件
        if calibration_file and os.path.exists(calibration_file):
            self.bev_transformer.load_calibration(calibration_file)
            self.use_calibration = True
        else:
            self.use_calibration = False

    def process_single_image(self, image_path):
        """
        处理单张图像

        参数:
            image_path: 图像路径

        返回:
            处理结果字典或None
        """
        orig_img = cv2.imread(image_path)
        if orig_img is None:
            return None

        results = {}

        # 步骤1：车道线分割
        stage1_result = self.lane_detector.run(orig_img)
        lane_result, success = _process_second_stage_simple(orig_img, stage1_result)

        if not success or lane_result is None:
            return None

        results['lane_detection'] = lane_result

        # 步骤2：BEV投影
        if self.use_calibration:
            bev_image = self.bev_transformer.create_bev_from_calibration(lane_result, self.camera_name)
        else:
            bev_image, _ = self.bev_transformer.create_bev_ipm(lane_result, self.camera_name)

        if bev_image is None:
            return None

        results['bev'] = bev_image

        # 步骤3：正交线交点角点检测
        corner_result, corner_data, lines_img = self.corner_detector.detect_orthogonal_corners(bev_image)

        results['bev_corner_detection'] = corner_result
        results['bev_corner_data'] = corner_data
        results['bev_lines'] = lines_img

        return results

    def process_folder(self, input_folder, output_folder):
        """
        处理文件夹

        参数:
            input_folder: 输入文件夹路径
            output_folder: 输出文件夹路径

        返回:
            bool: 是否处理成功
        """
        if not os.path.exists(input_folder):
            return False

        # 获取图像文件列表
        image_list = os.listdir(input_folder)
        image_list = [f for f in image_list if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

        if not image_list:
            return False

        # 清理并创建输出目录
        shutil.rmtree(output_folder, ignore_errors=True)

        # 创建子目录
        dirs = {
            'lane': os.path.join(output_folder, 'lane_detection'),
            'bev_corners': os.path.join(output_folder, 'bev_corners'),
            'data': os.path.join(output_folder, 'data')
        }

        for dir_path in dirs.values():
            os.makedirs(dir_path, exist_ok=True)

        # 处理所有图像
        for imgName in tqdm(image_list, desc="处理进度"):
            img_path = os.path.join(input_folder, imgName)
            results = self.process_single_image(img_path)

            if results is None:
                continue

            base_name = os.path.splitext(imgName)[0]

            # 保存车道线分割结果
            if 'lane_detection' in results:
                lane_path = os.path.join(dirs['lane'], f"{base_name}_lane.jpg")
                cv2.imwrite(lane_path, results['lane_detection'])

            # 保存BEV图像
            if 'bev' in results:
                bev_path = os.path.join(dirs['bev_corners'], f"{base_name}_bev.jpg")
                cv2.imwrite(bev_path, results['bev'])

            # 保存角点检测结果
            if 'bev_corner_detection' in results:
                corner_path = os.path.join(dirs['bev_corners'], f"{base_name}_bev_corners.jpg")
                cv2.imwrite(corner_path, results['bev_corner_detection'])

            # 保存角点数据
            if 'bev_corner_data' in results and results['bev_corner_data']:
                data_file = os.path.join(dirs['data'], f"{base_name}_bev_corners.json")
                corner_data = convert_numpy_to_python(results['bev_corner_data'])
                with open(data_file, 'w') as f:
                    json.dump(corner_data, f, indent=2)

        return True

    def visualize_results(self, results):
        """
        可视化结果

        参数:
            results: 处理结果字典
        """
        if not results:
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 步骤1：车道线分割
        if 'lane_detection' in results:
            axes[0].imshow(cv2.cvtColor(results['lane_detection'], cv2.COLOR_BGR2RGB))
            axes[0].set_title("步骤1：车道线分割")
            axes[0].axis('off')

        # BEV图像
        if 'bev' in results:
            axes[1].imshow(cv2.cvtColor(results['bev'], cv2.COLOR_BGR2RGB))
            axes[1].set_title("步骤2：BEV投影")
            axes[1].axis('off')

        # 步骤3：角点检测
        if 'bev_corner_detection' in results:
            axes[2].imshow(cv2.cvtColor(results['bev_corner_detection'], cv2.COLOR_BGR2RGB))
            corner_count = len(results['bev_corner_data']['corners']) if results['bev_corner_data'] else 0
            axes[2].set_title(f"步骤3：正交线交点角点 ({corner_count}/{self.max_corners}个)")
            axes[2].axis('off')

        plt.tight_layout()
        plt.show()


def main():
    """主函数：解析参数并启动处理流程"""
    parser = argparse.ArgumentParser(description='完整的车位线检测系统：分割 → BEV → 正交线交点角点检测')
    parser.add_argument('--mode', type=str, default='folder',
                        choices=['single', 'folder'],
                        help='处理模式: single(单张), folder(文件夹)')
    parser.add_argument('--input', type=str, required=True,
                        help='输入路径（图像或文件夹）')
    parser.add_argument('--output', type=str, default="./output",
                        help='输出文件夹路径')
    parser.add_argument('--model', type=str, default="pretrained/best.pth",
                        help='模型文件路径')
    parser.add_argument('--camera', type=str, default='front',
                        help='相机类型')
    parser.add_argument('--calibration', type=str, default=None,
                        help='校准文件路径（.json）')
    parser.add_argument('--bottom_ratio', type=float, default=None,
                        help='下椭圆半径比例')
    parser.add_argument('--top_ratio', type=float, default=None,
                        help='上椭圆半径比例')
    parser.add_argument('--cluster_threshold', type=int, default=100,
                        help='角点聚类阈值（像素）')
    parser.add_argument('--max_corners', type=int, default=2,
                        help='每张图最大角点输出数量')
    parser.add_argument('--min_distance', type=int, default=100,
                        help='两个角点之间的最小距离（像素）')
    parser.add_argument('--visualize', action='store_true',
                        help='是否可视化结果（仅单张模式）')

    args = parser.parse_args()

    # 创建处理管道
    pipeline = CompletePipeline(
        model_path=args.model,
        camera_name=args.camera,
        calibration_file=args.calibration,
        bottom_ratio=args.bottom_ratio,
        top_ratio=args.top_ratio,
        cluster_threshold=args.cluster_threshold,
        max_corners=args.max_corners,
        min_distance=args.min_distance
    )

    if args.mode == 'single':
        # 单张图像处理
        if not os.path.exists(args.input):
            return

        results = pipeline.process_single_image(args.input)

        if results:
            base_name = os.path.splitext(os.path.basename(args.input))[0]
            output_dir = args.output
            os.makedirs(output_dir, exist_ok=True)

            # 保存所有结果
            if 'lane_detection' in results:
                cv2.imwrite(os.path.join(output_dir, f"{base_name}_lane.jpg"), results['lane_detection'])

            if 'bev' in results:
                cv2.imwrite(os.path.join(output_dir, f"{base_name}_bev.jpg"), results['bev'])

            if 'bev_corner_detection' in results:
                cv2.imwrite(os.path.join(output_dir, f"{base_name}_bev_corners.jpg"), results['bev_corner_detection'])

            if 'bev_corner_data' in results and results['bev_corner_data']:
                corner_data = convert_numpy_to_python(results['bev_corner_data'])
                with open(os.path.join(output_dir, f"{base_name}_data.json"), 'w') as f:
                    json.dump(corner_data, f, indent=2)

            # 可视化
            if args.visualize:
                pipeline.visualize_results(results)

    elif args.mode == 'folder':
        # 批量处理
        pipeline.process_folder(args.input, args.output)


if __name__ == "__main__":
    main()

"""camera:
front
right_outer
left_outer
right_down
left_down
"""
"""
python test_image.py --mode folder --input D:\Parking_Space_Line_Detection\datasets\left_down --output D:\Parking_Space_Line_Detection\result\left_down --camera left_down --calibration D:\Parking_Space_Line_Detection\calibration\calibration_left_down_20260113_160438.json
python test_image.py --mode folder --input D:\Parking_Space_Line_Detection\datasets\left_outer --output D:\Parking_Space_Line_Detection\result\left_outer --camera left_outer --calibration D:\Parking_Space_Line_Detection\calibration\calibration_left_outer_20260113_160810.json
python test_image.py --mode folder --input D:\Parking_Space_Line_Detection\datasets\right_down --output D:\Parking_Space_Line_Detection\result\right_down --camera right_down --calibration D:\Parking_Space_Line_Detection\calibration\calibration_right_down_20251212_183208.json
python test_image.py --mode folder --input D:\Parking_Space_Line_Detection\datasets\right_outer --output D:\Parking_Space_Line_Detection\result\right_outer --camera right_outer --calibration D:\Parking_Space_Line_Detection\calibration\calibration_right_outer_20260113_161151.json
python test_image.py --mode folder --input D:\Parking_Space_Line_Detection\datasets\front --output D:\Parking_Space_Line_Detection\result\front --camera front --calibration D:\Parking_Space_Line_Detection\calibration\calibration_front_20251212_182201.json
"""



