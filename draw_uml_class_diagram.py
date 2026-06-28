import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def draw_class_box(ax, x, y, w, h, title, attrs, methods):
    ax.add_patch(Rectangle((x, y), w, h, facecolor='white', edgecolor='#2c3e50', linewidth=1.8))

    title_h = 0.65
    attrs_h = 1.2

    ax.add_patch(Rectangle((x, y + h - title_h), w, title_h, facecolor='#eef5ff', edgecolor='#2c3e50', linewidth=1.2))
    ax.add_patch(Rectangle((x, y + h - title_h - attrs_h), w, attrs_h, facecolor='#f8fbff', edgecolor='#2c3e50', linewidth=1.0))

    ax.text(x + w/2, y + h - title_h/2, title, ha='center', va='center', fontsize=12, fontweight='bold')

    start_y = y + h - title_h - 0.28
    for i, a in enumerate(attrs):
        ax.text(x + 0.2, start_y - i*0.32, a, ha='left', va='center', fontsize=10)

    m_start_y = y + h - title_h - attrs_h - 0.28
    for i, m in enumerate(methods):
        ax.text(x + 0.2, m_start_y - i*0.32, m, ha='left', va='center', fontsize=10)


def draw_diagram(out_png, out_svg):
    fig, ax = plt.subplots(figsize=(12, 6), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    ax.text(6, 5.7, 'UML类图：FaceRestorer 与 LamaInpainter', ha='center', va='center', fontsize=16, fontweight='bold')

    draw_class_box(ax, x=1.0, y=1.0, w=4.4, h=4.2, title='FaceRestorer', attrs=['- inpainter: LamaInpainter'], methods=['+ restore()', '+ detect_faces()', '+ restore_face()'])
    draw_class_box(ax, x=6.6, y=0.8, w=4.4, h=4.6, title='LamaInpainter', attrs=['- real_lama_available', '- model', '- device'], methods=['+ inpaint()', '+ _build_damage_mask()', '+ _inpaint_with_real_lama()'])

    diamond_center = (5.65, 3.2)
    d = 0.14
    diamond_pts = [
        (diamond_center[0], diamond_center[1] + d),
        (diamond_center[0] + d, diamond_center[1]),
        (diamond_center[0], diamond_center[1] - d),
        (diamond_center[0] - d, diamond_center[1])
    ]
    diamond = Polygon(diamond_pts, closed=True, facecolor='white', edgecolor='#2c3e50', linewidth=1.5)
    ax.add_patch(diamond)

    ax.plot([5.4, diamond_center[0] - d], [3.2, 3.2], color='#2c3e50', linewidth=1.5)

    arr = FancyArrowPatch((diamond_center[0] + d, 3.2), (6.6, 3.2), arrowstyle='->', mutation_scale=14, linewidth=1.5, color='#2c3e50')
    ax.add_patch(arr)

    ax.text(6.0, 3.45, 'composition', fontsize=9, color='#444')
    ax.text(5.25, 3.45, '1', fontsize=9, color='#444')
    ax.text(6.75, 3.45, '1', fontsize=9, color='#444')

    plt.tight_layout()
    fig.savefig(out_png, dpi=320, bbox_inches='tight')
    fig.savefig(out_svg, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    out_png = r'd:\desktop\many homework\毕设\PhotoRestoreAI\图4-4_UML类图_FaceRestorer_LamaInpainter.png'
    out_svg = r'd:\desktop\many homework\毕设\PhotoRestoreAI\图4-4_UML类图_FaceRestorer_LamaInpainter.svg'
    draw_diagram(out_png, out_svg)
    print(out_png)
    print(out_svg)
