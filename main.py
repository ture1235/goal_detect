import cv2
import numpy as np
import time
import json
import os
from collections import deque

# ============================================
# 配置参数
# ============================================
VIDEO_PATH = "/home/dutrue/Downloads/output.mp4"
OUTPUT_PATH = "output_detected.avi"
SHOW_WINDOW = True
ROI_TEMPLATE = None

# --- ROI 区域 (篮板周围检测区, 球只在这个区域内被检测) ---
# ROI_RECT = (266, 125, 80, 120)
# ROI_RECT = (702, 187, 208, 169)
ROI_RECT = None
# --- 篮筐矩形框 (绝对坐标, 必须在 ROI 内) ---
# 球穿过这个矩形才算进球
# HOOP_RECT = (735, 293, 77, 36)
HOOP_RECT = None

# --- 篮球形态学约束 ---
MIN_BALL_RADIUS = 7
MAX_BALL_RADIUS = 35
MIN_BALL_AREA = np.pi * MIN_BALL_RADIUS ** 2 * 0.5
MAX_BALL_AREA = np.pi * MAX_BALL_RADIUS ** 2 * 1.3
CIRCULARITY_THRESH = 0.68
FILL_RATIO_MIN = 0.50
BALL_BBOX_ASPECT_MIN = 0.45
BALL_BBOX_ASPECT_MAX = 2.2

# --- 短历史背景减除 (KNN) ---
FG_HISTORY = 15
FG_THRESH = 15

# --- 形态学 ---
MORPH_KERNEL_SIZE = 3

# --- 进球判定 ---
GOAL_TRAJECTORY_MAX_FRAMES = 20
GOAL_COOLDOWN_FRAMES = 30
MIN_GOAL_DOWNWARD_SPEED = 3


def detect_ball_from_contours(contours):
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_BALL_AREA or area > MAX_BALL_AREA:
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 10:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < CIRCULARITY_THRESH:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if radius < MIN_BALL_RADIUS or radius > MAX_BALL_RADIUS:
            continue
        fill_ratio = area / (np.pi * radius * radius)
        if fill_ratio < FILL_RATIO_MIN:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(bh, 1)
        if aspect < BALL_BBOX_ASPECT_MIN or aspect > BALL_BBOX_ASPECT_MAX:
            continue
        score = circularity * 0.5 + fill_ratio * 0.5
        candidates.append(((int(cx), int(cy)), int(radius), score))

    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates


class BallTracker:
    """
    球轨迹记录 + 进球判定
    ball_points: 记录所有检测到的球位置（用于画轨迹）
    _check_trajectory_goal: 只在 HOOP_RECT x 范围 + 上下穿越 判定进球
    """
    def __new__(cls, hoop_rect):
        if hoop_rect is None:
            return None
        return super().__new__(cls)

    def __init__(self, hoop_rect):
        self.hx, self.hy, self.hw, self.hh = hoop_rect
        self.hoop_top = self.hy
        self.hoop_bottom = self.hy + self.hh
        self.hoop_x1 = self.hx
        self.hoop_x2 = self.hx + self.hw
        self.ball_points = deque(maxlen=120)
        self.goal_count = 0
        self.goal_frames = []
        self.last_goal_frame = -GOAL_COOLDOWN_FRAMES

    def update(self, center, frame_id):
        x, y = center
        # print(f"更新球心: {x}, {y}")
        self.ball_points.append((x, y, frame_id))
        self._check_trajectory_goal(frame_id)

    def mark_miss(self, frame_id):
        self._check_trajectory_goal(frame_id)

    # ============================================================
    #  进球判定逻辑 - 核心在这里
    # ============================================================
    #  规则：
    #    1. 从 ball_points 中只取「x 在篮筐 x 范围内」的点
    #    2. 在最近 GOAL_TRAJECTORY_MAX_FRAMES(20) 帧内
    #       - 找到一个在篮筐「上方」的点 (y < hoop_top)
    #       - 再找到一个在篮筐「下方」的点 (y > hoop_bottom)
    #    3. 下方点必须在时间上晚于上方点
    #    4. 向下速度 > MIN_GOAL_DOWNWARD_SPEED(3) 像素/帧 才算进球
    # ============================================================
    def _check_trajectory_goal(self, current_frame_id):
        if current_frame_id - self.last_goal_frame <= GOAL_COOLDOWN_FRAMES:
            return

        hoop_pts = [(x, y, fid) for x, y, fid in self.ball_points
                    if self.hoop_x1 <= x <= self.hoop_x2]

        if len(hoop_pts) < 3:
            return

        above = None
        below = None

        for x, y, fid in reversed(hoop_pts):
            if fid < current_frame_id - GOAL_TRAJECTORY_MAX_FRAMES:
                break
            if y < self.hoop_top and above is None:
                above = (x, y, fid)
            if y > self.hoop_bottom and below is None:
                below = (x, y, fid)

        if above is not None and below is not None:
            x_a, y_a, fid_a = above
            x_b, y_b, fid_b = below
            if fid_b < fid_a:
                return
            dy = y_b - y_a
            df = max(1, fid_b - fid_a)
            speed = dy / df
            if speed > MIN_GOAL_DOWNWARD_SPEED:
                self.goal_count += 1
                self.goal_frames.append(current_frame_id)
                self.last_goal_frame = current_frame_id
                print(f"!!! 进球 #{self.goal_count}  帧号: {current_frame_id}  "
                      f"speed={speed:.1f}px/f  above@{fid_a} below@{fid_b}")
                self.ball_points.clear()

    def draw_trail(self, frame, color=(0, 255, 255)):
        pts = [(x, y) for x, y, _ in self.ball_points]
        for i in range(1, len(pts)):
            thickness = 2 if i > len(pts) - 5 else 1
            cv2.line(frame, pts[i - 1], pts[i], color, thickness)


def main():
    global ROI_TEMPLATE, ROI_RECT, HOOP_RECT
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("无法打开视频文件")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"视频: {width}x{height}, {fps:.1f}fps")

    # -------- 加载标定数据 --------
    # roi_template = None
    # if os.path.exists(CALIBRATION_FILE):
    #     with open(CALIBRATION_FILE, "r") as f:
    #         calib = json.load(f)
    #     roi_rect = calib["roi_rect"]
    #     hoop_rect = calib["hoop_rect"]
    #     print(f"已加载标定数据: {CALIBRATION_FILE}")
    #     if os.path.exists(TEMPLATE_FILE):
    #         roi_template = cv2.imread(TEMPLATE_FILE)
    #         print(f"已加载ROI模板: {TEMPLATE_FILE} ({roi_template.shape[1]}x{roi_template.shape[0]})")
    # else:
    #     roi_rect = ROI_RECT
    #     hoop_rect = HOOP_RECT
    #     print("未找到标定文件，使用代码中的默认配置")

    if ROI_RECT is None or HOOP_RECT is None:
        print("ROI_RECT 和 HOOP_RECT 不能为空")
        return
    rx, ry, rw, rh = ROI_RECT
    hx, hy, hw, hh = HOOP_RECT
    base_roi_rect = ROI_RECT  # 保存初始 ROI 位置，用于计算偏移
    base_hoop_rect = HOOP_RECT
    print(f"ROI: ({rx},{ry}) -> ({rx+rw},{ry+rh}) 尺寸={rw}x{rh}")
    print(f"Hoop: ({hx},{hy}) -> ({hx+hw},{hy+hh}) 尺寸={hw}x{hh}")
    if ROI_TEMPLATE is not None:
        print(f"模板匹配: 每{TEMPLATE_MATCH_INTERVAL}帧, 阈值={TEMPLATE_MATCH_THRESH}")

    fg_detector = cv2.createBackgroundSubtractorKNN(
        history=FG_HISTORY, dist2Threshold=300, detectShadows=False
    )

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                             (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    tracker = BallTracker(HOOP_RECT)
    if tracker is None:
        print("HOOP_RECT 不能为空")
        return



    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

    frame_count = 0
    goal_flash_counter = 0
    ball = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        display = frame.copy()

        # ==== 模板匹配：每N帧检查镜头是否偏移 ====
        if ROI_TEMPLATE is not None and frame_count % TEMPLATE_MATCH_INTERVAL == 0:
            result = cv2.matchTemplate(frame, ROI_TEMPLATE, MATCH_METHOD)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            if max_val >= TEMPLATE_MATCH_THRESH:
                new_rx, new_ry = max_loc
                offset_x = new_rx - base_roi_rect[0]
                offset_y = new_ry - base_roi_rect[1]
                rx = new_rx
                ry = new_ry
                hx = base_hoop_rect[0] + offset_x
                hy = base_hoop_rect[1] + offset_y
                tracker.hx = hx
                tracker.hy = hy
                tracker.hoop_x1 = hx
                tracker.hoop_x2 = hx + hw
                tracker.hoop_top = hy
                tracker.hoop_bottom = hy + hh
                print(f"[帧{frame_count}] 模板匹配成功 confidence={max_val:.3f}  "
                      f"ROI新位置=({rx},{ry}) 偏移=({offset_x:+d},{offset_y:+d})")
                # 更新模板位置，我们假装镜头是缓慢变化的
                ROI_TEMPLATE = frame[ry:ry+rh, rx:rx+rw]
            else:
                print(f"[帧{frame_count}] 模板匹配置信度不足: {max_val:.3f} < {TEMPLATE_MATCH_THRESH}, 保持原位置")

        # ==== 1. 背景减除 (全图) ====
        fg_mask = fg_detector.apply(frame, learningRate=0.01)
        _, fg_bin_full = cv2.threshold(fg_mask, FG_THRESH, 255, cv2.THRESH_BINARY)
        fg_bin_full = cv2.morphologyEx(fg_bin_full, cv2.MORPH_OPEN, morph_kernel)
        fg_bin_full = cv2.morphologyEx(fg_bin_full, cv2.MORPH_CLOSE, close_kernel)

        # ==== 2. 在全图找球 (轨迹显示需要全图) ====
        ball_for_trail = None
        ball_for_goal = None
        contours, _ = cv2.findContours(fg_bin_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = detect_ball_from_contours(contours)
        if candidates:
            # print(f"找到 {len(candidates)} 个候选球")
            # print(candidates)
            abs_center, radius, _score = candidates[0]
            # print(f"选中球心: {abs_center} 半径={radius}")
            ball_for_trail = (abs_center, radius)
            if tracker.hoop_x1 <= abs_center[0] <= tracker.hoop_x2:
                ball_for_goal = (abs_center, radius)

        # ROI 裁剪 (用于右下角调试窗)
        fg_bin_roi = fg_bin_full[ry:ry+rh, rx:rx+rw]

        # ==== 3. 更新跟踪器 ====
        if ball_for_trail is not None:
            tracker.update(ball_for_trail[0], frame_count)
            cv2.circle(display, ball_for_trail[0], ball_for_trail[1], (0, 255, 0), 2)
            cv2.putText(display, "Ball", (ball_for_trail[0][0] - 15, ball_for_trail[0][1] - ball_for_trail[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            tracker.mark_miss(frame_count)

        # ==== 4. 绘制 ====
        tracker.draw_trail(display)

        if tracker.goal_count > 0 and frame_count - tracker.last_goal_frame < 25:
            goal_flash_counter += 1
            if (goal_flash_counter // 3) % 2 == 0:
                overlay = display.copy()
                cv2.rectangle(overlay, (0, 0), (width, height), (0, 255, 255), -1)
                display = cv2.addWeighted(overlay, 0.15, display, 0.85, 0)

        cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 2)
        cv2.rectangle(display, (hx, hy), (hx + hw, hy + hh), (0, 0, 255), 2)
        hoop_center_x = hx + hw // 2
        hoop_center_y = hy + hh // 2
        cv2.putText(display, "Hoop", (hoop_center_x - 18, hoop_center_y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        cv2.putText(display, f"Goals: {tracker.goal_count}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(display, f"Frame: {frame_count} pts:{len(tracker.ball_points)}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if ball_for_trail is not None:
            c, r = ball_for_trail
            cv2.putText(display, f"Ball@({c[0]},{c[1]}) r={r}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 右下角：ROI 运动特写
        debug_h = height // 3
        debug_w = width // 3
        roi_disp = cv2.cvtColor(fg_bin_roi, cv2.COLOR_GRAY2BGR)
        roi_disp[fg_bin_roi > 0] = (0, 255, 255)
        roi_disp = cv2.resize(roi_disp, (debug_w, debug_h), interpolation=cv2.INTER_NEAREST)
        display[10:10 + debug_h, width - debug_w - 10:width - 10] = roi_disp
        cv2.putText(display, "Motion", (width - debug_w - 10, 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        if SHOW_WINDOW:
            cv2.imshow("Goal Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                print(f"暂停在帧 {frame_count}，按任意键继续...")
                cv2.waitKey(0)
            # time.sleep(0.08)

        out.write(display)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\n处理完成。总进球数: {tracker.goal_count}")
    if tracker.goal_frames:
        print(f"进球帧号: {tracker.goal_frames}")



CALIBRATION_FILE = "calibration.json"
TEMPLATE_FILE = "roi_template.png"
TEMPLATE_MATCH_INTERVAL = 100        # 每100帧做一次模板匹配
TEMPLATE_MATCH_THRESH = 0.75         # 匹配置信度阈值
MATCH_METHOD = cv2.TM_CCOEFF_NORMED  # 模板匹配方法


def calibrate():
    """
    标定模式：鼠标拖拽绘制两个矩形
      第1次拖拽: 绘制 ROI 区域 (黄色框)
      第2次拖拽: 绘制篮筐区域 (红色框)
      按 r 重置  按 s 保存并退出  按 q 不保存退出
    """
    global ROI_TEMPLATE, ROI_RECT, HOOP_RECT

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("无法打开视频文件")
        return
    n = 0
    while n < 300:
        n += 1
        ret, frame = cap.read()
        if not ret:
            print("视频帧数不足300帧")
            cap.release()
            return
    cap.release()
    print(f"在视频第 {n} 帧进行标定")

    # -------- 状态 --------
    state_data = {
        "drawing": False,
        "start_pt": None,
        "current_pt": None,
        "rects": [],        # [(x, y, w, h), ...]  0=ROI, 1=Hoop
        "mode_index": 0,    # 0=正在画ROI, 1=正在画Hoop
        "mode_label": ["ROI区域", "篮筐区域"],
        "mode_color": [(255, 255, 0), (0, 0, 255)],
    }

    def on_mouse(event, x, y, flags, param):
        s = param
        if event == cv2.EVENT_LBUTTONDOWN:
            s["drawing"] = True
            s["start_pt"] = (x, y)
            s["current_pt"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and s["drawing"]:
            s["current_pt"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and s["drawing"]:
            s["drawing"] = False
            x1, y1 = s["start_pt"]
            x2, y2 = (x, y)
            if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
                print("  矩形太小，请重新拖拽")
                return
            rx = min(x1, x2)
            ry = min(y1, y2)
            rw = abs(x2 - x1)
            rh = abs(y2 - y1)
            s["rects"].append((rx, ry, rw, rh))
            idx = s["mode_index"]
            s["mode_index"] = min(s["mode_index"] + 1, 1)
            print(f"  {s['mode_label'][idx]}: ({rx}, {ry}, {rw}, {rh})")
            if s["mode_index"] >= len(s["mode_label"]):
                print("  标定完成！按 s 保存，按 r 重新标定")

    cv2.namedWindow("Calibrate")
    cv2.setMouseCallback("Calibrate", on_mouse, state_data)

    print("\n=== 标定模式 ===")
    print("  用鼠标拖拽绘制矩形：")
    print("    第1次拖拽 -> ROI 区域 (黄色框)")
    print("    第2次拖拽 -> 篮筐区域 (红色框)")
    print("  按 r 重置  按 s 保存并退出  按 q 不保存退出\n")

    while True:
        disp = frame.copy()

        # 绘制已完成的矩形
        for i, (rx_r, ry_r, rw_r, rh_r) in enumerate(state_data["rects"]):
            color = state_data["mode_color"][i]
            cv2.rectangle(disp, (rx_r, ry_r), (rx_r + rw_r, ry_r + rh_r), color, 2)
            label = state_data["mode_label"][i]
            cv2.putText(disp, f"{label} ({rx_r},{ry_r},{rw_r},{rh_r})",
                        (rx_r, ry_r - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 绘制正在拖拽的矩形
        if state_data["drawing"] and state_data["mode_index"] < len(state_data["mode_label"]):
            color = state_data["mode_color"][state_data["mode_index"]]
            cv2.rectangle(disp, state_data["start_pt"], state_data["current_pt"], color, 2)

        # 提示文字
        if state_data["mode_index"] < len(state_data["mode_label"]):
            hint = f"请拖拽绘制 {state_data['mode_label'][state_data['mode_index']]}"
            cv2.putText(disp, hint, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        state_data["mode_color"][state_data["mode_index"]], 2)
        else:
            cv2.putText(disp, "标定完成! 按 's' 保存, 按 'r' 重新标定", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Calibrate", disp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("未保存，退出标定")
            break
        elif key == ord('r'):
            state_data["rects"].clear()
            state_data["mode_index"] = 0
            state_data["drawing"] = False
            print("已重置")
        elif key == ord('s'):
            if len(state_data["rects"]) < 2:
                print("尚未完成两个矩形的标定！")
            else:
                roi_rect = state_data["rects"][0]
                hoop_rect = state_data["rects"][1]
                # 校验篮筐在 ROI 内
                rx_r, ry_r, rw_r, rh_r = roi_rect
                hx_r, hy_r, hw_r, hh_r = hoop_rect
                if not (rx_r <= hx_r and ry_r <= hy_r
                        and rx_r + rw_r >= hx_r + hw_r
                        and ry_r + rh_r >= hy_r + hh_r):
                    print("警告: 篮筐区域不完全在 ROI 区域内，请重新标定！")
                    continue

                # 保存标定数据,并传值给 ROI_RECT 和 HOOP_RECT
                calib_data = {
                    "roi_rect": roi_rect,
                    "hoop_rect": hoop_rect,
                    "frame_num": n,
                }
                with open(CALIBRATION_FILE, "w") as f:
                    json.dump(calib_data, f, indent=2)
                print(f"标定数据已保存到 {CALIBRATION_FILE}")
                # 传值给 ROI_RECT 和 HOOP_RECT
                ROI_RECT = roi_rect
                HOOP_RECT = hoop_rect
                print(f"ROI_RECT: {ROI_RECT}")
                print(f"HOOP_RECT: {HOOP_RECT}")

                # 保存 ROI 模板图像 (用于后续模板匹配)
                ROI_TEMPLATE = frame[ry_r:ry_r + rh_r, rx_r:rx_r + rw_r].copy()
                cv2.imwrite(TEMPLATE_FILE, ROI_TEMPLATE)
                print(f"ROI模板已保存到 {TEMPLATE_FILE} ({rw_r}x{rh_r})")

                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 先运行 calibrate() 标定，保存完后程序退出
    # 标定完成后注释掉 calibrate()，再运行 main()
    calibrate()
    main()
