import os
import re
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

# ============================================================
# matplotlib 中文显示设置（Mac 常用）
# 如果 Arial Unicode MS 不存在，可改成：
# ['PingFang SC', 'Heiti SC', 'STHeiti', 'SimHei', 'Arial Unicode MS']
# ============================================================
matplotlib.rcParams["font.sans-serif"] = [
    "Arial Unicode MS",
    "PingFang SC",
    "Heiti SC",
    "STHeiti",
    "SimHei"
]
matplotlib.rcParams["axes.unicode_minus"] = False

# ============================================================
# 用户参数区：只需要改这里
# ============================================================

# 运行时会弹窗选择总文件夹，这里可留空
root_dir = ""

# 水平基线参数：左右两端各取多少个点求平均
EDGE_POINTS = 10

# 至少多少个连续点才认为是有效峰区域
MIN_PEAK_POINTS = 5

# 磨损率公式：面积平均值 / WEAR_DIVISOR
WEAR_DIVISOR = 24000

# 图片分辨率
PLOT_DPI = 150

# 是否按txt文件名自然排序
USE_NATURAL_SORT = True


# ============================================================
# 工具函数
# ============================================================
def natural_key(text):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', text)]


def safe_mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def get_result_dir(root):
    base = os.path.join(root, "处理结果")
    if not os.path.exists(base):
        os.makedirs(base)
        return base

    idx = 1
    while True:
        new_dir = os.path.join(root, f"处理结果_{idx}")
        if not os.path.exists(new_dir):
            os.makedirs(new_dir)
            return new_dir
        idx += 1


def choose_root_dir():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(title="请选择总文件夹（包含各样品子文件夹）")
    root.destroy()
    return folder


def sort_file_list(file_list):
    if USE_NATURAL_SORT:
        return sorted(file_list, key=natural_key)
    return sorted(file_list)


# ============================================================
# 读取txt：适配你发来的这种格式
# ============================================================
def read_three_curves_from_txt(txt_path):
    """
    读取一个txt中的三条曲线。
    兼容格式：
    - 前3行表头：
        Profile 1   Profile 2   Profile 3
        x y         x y         x y
        [m] [m]     [m] [m]     [m] [m]
    - 数据区每行理论上最多6个字段：x1 y1 x2 y2 x3 y3
    - 缺失值用 '-' 表示

    返回：
    [
        (x1, z1),
        (x2, z2),
        (x3, z3)
    ]
    """
    curves_raw = [[], [], []]

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    if len(lines) <= 3:
        raise ValueError(f"文件内容不足，无法读取数据：{txt_path}")

    data_lines = lines[3:]

    for line in data_lines:
        line = line.strip()
        if not line:
            continue

        tokens = re.findall(r'-|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', line)

        if not tokens:
            continue

        values = []
        for tok in tokens:
            if tok == "-":
                values.append(np.nan)
            else:
                try:
                    values.append(float(tok))
                except ValueError:
                    values.append(np.nan)

        while len(values) < 6:
            values.append(np.nan)

        x1, z1, x2, z2, x3, z3 = values[:6]

        if not np.isnan(x1) and not np.isnan(z1):
            curves_raw[0].append([x1, z1])
        if not np.isnan(x2) and not np.isnan(z2):
            curves_raw[1].append([x2, z2])
        if not np.isnan(x3) and not np.isnan(z3):
            curves_raw[2].append([x3, z3])

    curves = []
    for i, pts in enumerate(curves_raw, start=1):
        if len(pts) == 0:
            raise ValueError(f"文件中第{i}条曲线为空：{txt_path}")
        arr = np.asarray(pts, dtype=float)
        x = arr[:, 0]
        z = arr[:, 1]
        curves.append((x, z))

    return curves


# ============================================================
# 面积/深度计算
# ============================================================
def find_main_peak_region(x, diff, min_peak_points=5):
    positive_idx = np.where(diff > 0)[0]
    if len(positive_idx) == 0:
        return None

    regions = []
    start = positive_idx[0]
    prev = positive_idx[0]

    for idx in positive_idx[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            regions.append((start, prev))
            start = idx
            prev = idx
    regions.append((start, prev))

    valid_regions = []
    for s, e in regions:
        if e - s + 1 >= min_peak_points:
            area = np.trapezoid(diff[s:e + 1], x[s:e + 1])
            valid_regions.append((s, e, area))

    if not valid_regions:
        return None

    best = max(valid_regions, key=lambda t: t[2])
    return best[0], best[1]


def calc_area_depth(x, z, edge_points=10, min_peak_points=5):
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)

    if len(x) != len(z):
        raise ValueError("x 和 z 长度不一致")

    if len(x) < 2 * edge_points + 1:
        return {
            "ok": False,
            "reason": "点数太少，无法计算基线",
            "baseline": np.nan,
            "area": 0.0,
            "depth": 0.0,
            "peak_region": None,
            "depth_idx": None,
            "left_mean": np.nan,
            "right_mean": np.nan
        }

    left_mean = np.mean(z[:edge_points])
    right_mean = np.mean(z[-edge_points:])
    baseline = (left_mean + right_mean) / 2.0

    diff = baseline - z

    region = find_main_peak_region(x, diff, min_peak_points=min_peak_points)
    if region is None:
        return {
            "ok": False,
            "reason": "未找到有效峰区域",
            "baseline": baseline,
            "area": 0.0,
            "depth": 0.0,
            "peak_region": None,
            "depth_idx": None,
            "left_mean": left_mean,
            "right_mean": right_mean
        }

    s, e = region
    x_peak = x[s:e + 1]
    diff_peak = diff[s:e + 1]

    area = np.trapezoid(diff_peak, x_peak)
    depth = np.max(diff_peak)
    depth_idx = s + np.argmax(diff_peak)

    return {
        "ok": True,
        "reason": "",
        "baseline": baseline,
        "area": float(area),
        "depth": float(depth),
        "peak_region": (s, e),
        "depth_idx": int(depth_idx),
        "left_mean": float(left_mean),
        "right_mean": float(right_mean)
    }


# ============================================================
# 作图
# ============================================================
def plot_curve_result(x, z, result, save_path, title=""):
    baseline = result["baseline"]
    peak_region = result["peak_region"]
    depth_idx = result["depth_idx"]
    area = result["area"]
    depth = result["depth"]
    ok = result["ok"]
    reason = result["reason"]

    plt.figure(figsize=(8.5, 5.0))

    plt.plot(x, z, linewidth=1.2, label="Raw Curve")

    if not np.isnan(baseline):
        plt.axhline(y=baseline, linestyle="--", linewidth=1.2, label="Baseline")

    if ok and peak_region is not None:
        s, e = peak_region
        x_fill = x[s:e + 1]
        z_fill = z[s:e + 1]
        baseline_fill = np.full_like(x_fill, baseline)

        plt.fill_between(
            x_fill,
            z_fill,
            baseline_fill,
            where=(baseline_fill >= z_fill),
            alpha=0.35,
            label="Peak Area"
        )

    if ok and depth_idx is not None:
        plt.scatter([x[depth_idx]], [z[depth_idx]], s=35, label="Max Depth Point")
        plt.vlines(
            x=x[depth_idx],
            ymin=z[depth_idx],
            ymax=baseline,
            linestyles=":",
            linewidth=1.1,
            label=f"Depth = {depth:.6g}"
        )

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()

    if not np.isnan(baseline):
        info_text = (
            f"Area = {area:.6g}\n"
            f"Depth = {depth:.6g}\n"
            f"Baseline = {baseline:.6g}"
        )
    else:
        info_text = (
            f"Area = {area:.6g}\n"
            f"Depth = {depth:.6g}\n"
            f"Baseline = NaN"
        )

    if not ok:
        info_text += f"\nStatus = Failed\nReason = {reason}"
    else:
        info_text += "\nStatus = OK"

    plt.text(
        0.02,
        0.98,
        info_text,
        transform=plt.gca().transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.2)
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI)
    plt.close()


# ============================================================
# 主程序
# ============================================================
def main():
    global root_dir

    selected_dir = choose_root_dir()
    if not selected_dir:
        print("未选择文件夹，程序已退出。")
        return

    root_dir = selected_dir

    if not os.path.isdir(root_dir):
        print(f"错误：root_dir 不存在或不是文件夹 -> {root_dir}")
        return

    result_dir = get_result_dir(root_dir)
    excel_path = os.path.join(result_dir, "result.xlsx")
    log_path = os.path.join(result_dir, "process_log.txt")

    sample_names = [
        name for name in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, name))
    ]

    sample_names = [name for name in sample_names if not name.startswith("处理结果")]
    sample_names = sort_file_list(sample_names)

    all_rows = []
    log_lines = []

    log_lines.append(f"总文件夹：{root_dir}")
    log_lines.append(f"结果文件夹：{result_dir}")
    log_lines.append("开始处理...\n")

    for sample_name in sample_names:
        sample_dir = os.path.join(root_dir, sample_name)
        sample_result_dir = os.path.join(result_dir, sample_name)
        safe_mkdir(sample_result_dir)

        txt_files = [f for f in os.listdir(sample_dir) if f.lower().endswith(".txt")]
        txt_files = sort_file_list(txt_files)

        if len(txt_files) == 0:
            log_lines.append(f"[跳过] 样品 {sample_name}：没有找到txt文件")
            continue

        areas = []
        depths = []
        curve_infos = []

        curve_counter = 1

        log_lines.append(f"\n===== 样品：{sample_name} =====")
        log_lines.append(f"txt文件数：{len(txt_files)}")

        for txt_file in txt_files:
            txt_path = os.path.join(sample_dir, txt_file)
            txt_stem = os.path.splitext(txt_file)[0]

            try:
                curves = read_three_curves_from_txt(txt_path)
            except Exception as e:
                log_lines.append(f"[失败] 读取文件失败：{txt_file} | 原因：{e}")
                continue

            for curve_idx, (x, z) in enumerate(curves, start=1):
                result = calc_area_depth(
                    x,
                    z,
                    edge_points=EDGE_POINTS,
                    min_peak_points=MIN_PEAK_POINTS
                )

                fig_name = f"{curve_counter:02d}_{txt_stem}_curve{curve_idx}.png"
                fig_path = os.path.join(sample_result_dir, fig_name)

                title = f"{sample_name} | {txt_file} | curve {curve_idx}"
                plot_curve_result(x, z, result, fig_path, title=title)

                areas.append(result["area"])
                depths.append(result["depth"])

                curve_infos.append({
                    "curve_no": curve_counter,
                    "txt_file": txt_file,
                    "curve_in_txt": curve_idx,
                    "figure_name": fig_name,
                    "ok": result["ok"],
                    "reason": result["reason"],
                    "area": result["area"],
                    "depth": result["depth"]
                })

                if result["ok"]:
                    log_lines.append(
                        f"[成功] {txt_file} - curve{curve_idx} | "
                        f"面积={result['area']:.6g}, 深度={result['depth']:.6g}"
                    )
                else:
                    log_lines.append(
                        f"[异常] {txt_file} - curve{curve_idx} | "
                        f"面积=0, 深度=0 | 原因：{result['reason']}"
                    )

                curve_counter += 1

        if len(areas) == 0:
            log_lines.append(f"[跳过] 样品 {sample_name}：无有效曲线")
            continue

        area_mean = float(np.mean(areas))
        depth_mean = float(np.mean(depths))
        wear_rate = float(area_mean / WEAR_DIVISOR)

        row = {
            "sample": sample_name,
            "area_mean": area_mean,
            "depth_mean": depth_mean,
            "wear_rate": wear_rate
        }

        for i in range(12):
            row[f"area_{i+1}"] = areas[i] if i < len(areas) else np.nan
        for i in range(12):
            row[f"depth_{i+1}"] = depths[i] if i < len(depths) else np.nan

        all_rows.append(row)

        detail_df = pd.DataFrame(curve_infos)
        detail_excel_path = os.path.join(sample_result_dir, f"{sample_name}_curve_detail.xlsx")
        detail_df.to_excel(detail_excel_path, index=False)

        log_lines.append(
            f"[样品完成] {sample_name} | "
            f"面积平均值={area_mean:.6g}, 深度平均值={depth_mean:.6g}, 磨损率={wear_rate:.6g}"
        )

    if len(all_rows) == 0:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines))
        print("没有生成有效结果，请检查数据格式或峰识别参数。")
        print(f"日志已保存：{log_path}")
        return

    result_df = pd.DataFrame(all_rows)

    columns = (
        ["sample"]
        + [f"area_{i}" for i in range(1, 13)]
        + [f"depth_{i}" for i in range(1, 13)]
        + ["area_mean", "depth_mean", "wear_rate"]
    )

    for col in columns:
        if col not in result_df.columns:
            result_df[col] = np.nan

    result_df = result_df[columns]
    result_df.to_excel(excel_path, index=False)

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print("处理完成")
    print(f"结果Excel：{excel_path}")
    print(f"处理日志：{log_path}")
    print("识别图与样品明细表：保存在各样品子文件夹中")


if __name__ == "__main__":
    main()
