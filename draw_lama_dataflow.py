import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def add_box(ax, x, y, w, h, text):
    rect = Rectangle((x, y), w, h, facecolor='#f7fbff', edgecolor='#3b6ea5', linewidth=1.4)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9.5)


def add_arrow(ax, x1, y1, x2, y2):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->', mutation_scale=12, linewidth=1.5, color='#555')
    ax.add_patch(arr)


def draw_flow(out_png, out_svg):
    fig, ax = plt.subplots(figsize=(22, 4.6), dpi=220)
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 4.6)
    ax.axis('off')

    ax.text(11, 4.25, 'LaMa 推理数据流程图', ha='center', va='center', fontsize=16, fontweight='bold')

    steps = [
        '输入图像\n(BGR)', 'BGR转RGB', '归一化\n[0,1]', '转Tensor', '反射填充',
        'LaMa模型', '裁剪', '反归一化', 'RGB转BGR', '输出图像\n(BGR)'
    ]

    x0, y, w, h, gap = 0.6, 1.35, 1.85, 1.35, 0.3
    xs = []
    for i, s in enumerate(steps):
        x = x0 + i * (w + gap)
        xs.append(x)
        add_box(ax, x, y, w, h, s)

    for i in range(len(steps) - 1):
        add_arrow(ax, xs[i] + w, y + h/2, xs[i+1], y + h/2)

    plt.tight_layout()
    fig.savefig(out_png, dpi=320, bbox_inches='tight')
    fig.savefig(out_svg, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    out_png = r'd:\desktop\many homework\毕设\PhotoRestoreAI\图3-3_LaMa推理数据流程图.png'
    out_svg = r'd:\desktop\many homework\毕设\PhotoRestoreAI\图3-3_LaMa推理数据流程图.svg'
    draw_flow(out_png, out_svg)
    print(out_png)
    print(out_svg)
