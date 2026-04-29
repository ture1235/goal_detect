# 篮球进球检测 (Basketball Goal Detection)

基于 OpenCV 的篮球进球实时检测系统。利用背景减除 + 形态学约束识别篮球，结合轨迹跟踪判定进球，支持镜头偏移自动校正。

---

## 环境要求

- Python 3.7+
- OpenCV (`opencv-python`)
- NumPy

```bash
pip install opencv-python numpy
```

---

## 快速上手

### 第一步：配置视频路径

修改 `tt.py` 顶部配置：

```python
VIDEO_PATH = "/path/to/your/video.mp4"   # 输入视频路径
OUTPUT_PATH = "output_detected.avi"       # 输出视频路径
```

### 第二步：标定区域

运行程序，会自动跳转到视频第 300 帧的标定界面：

```bash
python tt.py
```

在标定窗口中，用**鼠标拖拽**依次绘制两个矩形：

| 顺序 | 绘制内容 | 框颜色 | 说明 |
|:---:|:---|:---:|:---|
| 1 | **ROI 区域** | 黄色 | 篮板及篮筐周围区域，球检测的参考范围 |
| 2 | **篮筐区域** | 红色 | 篮筐所在矩形，球穿越此区域判定为进球 |

> **注意：** 篮筐区域必须完全在 ROI 区域内，否则标定不会通过。

**标定窗口操作键：**

| 按键 | 功能 |
|:---:|:---|
| 鼠标拖拽 | 绘制矩形 |
| `s` | 保存标定并退出 |
| `r` | 重置，重新标定 |
| `q` | 不保存退出 |

保存成功后，会生成两个文件：
- `calibration.json` — 标定坐标数据
- `roi_template.png` — ROI 模板图像（用于镜头偏移校正）

### 第三步：运行检测



```python
if __name__ == "__main__":
    calibrate()  
    main()          # 直接运行检测
```

---

## 显示窗口说明

| 位置 | 内容 | 颜色/标记 |
|:---:|:---|:---|
| 全图 | ROI 区域框 | 黄色矩形 `ROI区域` |
| 全图 | 篮筐区域框 | 红色矩形 `Hoop` |
| 全图 | 检测到的篮球 | 绿色圆圈 + `Ball` 标签 |
| 全图 | 篮球运动轨迹 | 黄色线条（最近 5 个点加粗） |
| 全图 | 进球闪烁提示 | 黄色覆盖层闪烁 ~25 帧 |
| 左上角 | 进球计数 / 帧号 / 球坐标 | 白色文字 |
| 右下角 | ROI 区域运动特写 | 黄色高亮 + `Motion` 标签 |

**运行中键盘操作：**

| 按键 | 功能 |
|:---:|:---|
| `q` | 退出程序 |
| 空格 | 暂停，按任意键继续 |

---

## 进球判定逻辑

1. 球心 **x 坐标**在篮筐矩形 x 范围内
2. 最近 **20 帧**内存在：
   - 一个点位于篮筐**上方**（y < 篮筐上沿）
   - 一个点位于篮筐**下方**（y > 篮筐下沿）
   - 下方点帧号晚于上方点（向下运动）
3. 向下速度 **> 3 像素/帧**
4. 进球后有 **30 帧冷却**间隔，避免重复判定

检测到进球时，终端会打印详细信息：

```
!!! 进球 #1  帧号: 523  speed=5.2px/f  above@510 below@518
```

---

## 镜头偏移自动校正

如果拍摄过程中镜头有轻微移动，系统会自动跟踪 ROI 位置的变化：

- **每 100 帧**用 `cv2.matchTemplate` 在当前帧搜索 ROI 模板
- 匹配置信度 ≥ **0.75** 时，自动更新 ROI 和篮筐位置
- 篮筐框随 ROI 同步偏移，确保进球判定不受影响
- 匹配失败时保持原位置不变

终端会输出匹配日志：

```
[帧100] 模板匹配成功 confidence=0.892  ROI新位置=(710,192) 偏移=(+8,+5)
[帧200] 模板匹配置信度不足: 0.612 < 0.75, 保持原位置
```

相关配置常量（`tt.py` 顶部）：

```python
TEMPLATE_MATCH_INTERVAL = 100        # 匹配间隔帧数
TEMPLATE_MATCH_THRESH = 0.75         # 匹配置信度阈值
MATCH_METHOD = cv2.TM_CCOEFF_NORMED  # 匹配算法
```

---

## 可调参数

`tt.py` 顶部提供以下关键参数，可根据实际场景调整：

### 篮球形态学约束

```python
MIN_BALL_RADIUS = 7          # 最小球半径（像素）
MAX_BALL_RADIUS = 35         # 最大球半径（像素）
CIRCULARITY_THRESH = 0.68    # 圆形度阈值（0~1，越高越圆）
FILL_RATIO_MIN = 0.50        # 最小填充率
BALL_BBOX_ASPECT_MIN = 0.45  # 包围盒最小长宽比
BALL_BBOX_ASPECT_MAX = 2.2   # 包围盒最大长宽比
```

### 背景减除

```python
FG_HISTORY = 15              # KNN 历史帧数（越小对运动越敏感）
FG_THRESH = 15               # 前景二值化阈值
```

### 进球判定

```python
GOAL_TRAJECTORY_MAX_FRAMES = 20   # 轨迹回溯帧数
GOAL_COOLDOWN_FRAMES = 30          # 进球冷却帧数
MIN_GOAL_DOWNWARD_SPEED = 3        # 最低向下速度（像素/帧）
```

---

## 输出

- `output_detected.avi` — 带标注的检测结果视频
- `calibration.json` — 标定数据
- `roi_template.png` — ROI 模板图像

---

## 常见问题

**Q: 篮球检测不到？**
- 检查 `MIN_BALL_RADIUS` / `MAX_BALL_RADIUS` 是否与视频中篮球实际像素大小匹配
- 适当降低 `CIRCULARITY_THRESH`（如 0.55）
- 降低 `FG_THRESH`（如 10）使前景更敏感

**Q: 误检太多（把人脸/皮肤/锥桶当球）？**
- 提高 `CIRCULARITY_THRESH`（如 0.72）
- 提高 `FILL_RATIO_MIN`（如 0.60）
- 缩小 `BALL_BBOX_ASPECT_MIN` ~ `MAX` 范围

**Q: 进球不判定？**
- 检查篮筐框是否准确覆盖篮筐
- 降低 `MIN_GOAL_DOWNWARD_SPEED`（如 2）
- 增大 `GOAL_TRAJECTORY_MAX_FRAMES`（如 30）
