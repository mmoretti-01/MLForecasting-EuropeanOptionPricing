"""Fixed, unnumbered SVG illustrations for forecasting."""


def feature_horizon_diagram():
    left, y, cell, count = 72, 65, 34, 20
    origin = left + 13 * cell
    grid = "".join(
        f'<rect x="{left + i * cell}" y="{y}" width="{cell}" height="32" '
        'fill="none" stroke="#8291a6" stroke-width="1"/>'
        for i in range(count)
    )
    feature_start = left + 5 * cell
    horizon_end = left + count * cell
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 142" width="820" height="142">
      <g font-family="Arial, sans-serif">
        <text x="72" y="25" fill="#4385ef" font-size="14">Feature window</text>
        <text x="512" y="25" fill="#d8922e" font-size="14">Forecast horizon</text>
        {grid}
        <rect x="{feature_start}" y="52" width="{origin-feature_start}" height="58" rx="3"
              fill="none" stroke="#4385ef" stroke-width="2.5"/>
        <rect x="{origin}" y="58" width="{horizon_end-origin}" height="46" rx="3"
              fill="none" stroke="#e59a35" stroke-width="2.5"/>
        <path d="M{origin} 43 V116" stroke="#8291a6" stroke-width="1.5" stroke-dasharray="4 4"/>
        <text x="{origin}" y="136" text-anchor="middle" fill="#8291a6" font-size="12">Forecast origin</text>
      </g>
    </svg>"""


def walk_forward_diagram():
    y, height = 58, 38
    pieces = (
        (24, 270, "Training", "#4385ef"),
        (299, 112, "Validation", "#25a478"),
        (416, 112, "Validation", "#25a478"),
        (533, 112, "Validation", "#25a478"),
        (650, 146, "Final test", "#e59a35"),
    )
    shapes = []
    for x, width, label, color in pieces:
        shapes.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="5" '
                      f'fill="none" stroke="{color}" stroke-width="2.5"/>')
        shapes.append(f'<text x="{x + width / 2}" y="{y + 24}" text-anchor="middle" '
                      f'fill="{color}" font-size="13">{label}</text>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 120" width="820" height="120">
      <g font-family="Arial, sans-serif">
        {''.join(shapes)}
        <text x="24" y="115" fill="#8291a6" font-size="11">Earlier data</text>
        <text x="796" y="115" text-anchor="end" fill="#8291a6" font-size="11">Later data</text>
      </g>
    </svg>"""
