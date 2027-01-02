"""Fixed candle-grid illustration of correlation and feature windows."""


def correlation_diagram(show_correlation=True):
    cell, left, grid_y = 34, 172, 65
    blue_start, orange_start, lookback = 3, 5, 3
    blue_x = left + blue_start * cell
    orange_x = left + orange_start * cell
    width = lookback * cell
    block_x, block_width = left + 2 * cell, 9 * cell
    grid = "".join(
        f'<rect x="{left + i * cell}" y="{grid_y}" width="{cell}" height="{cell}" '
        'fill="none" stroke="#8291a6" stroke-width="1"/>'
        for i in range(14)
    )
    a, b = blue_x + width, orange_x + width
    block = (f'<rect x="{block_x}" y="42" width="{block_width}" height="78" rx="3" '
             'fill="none" stroke="#25a478" stroke-width="2.5"/>'
             f'<text x="{block_x + block_width / 2}" y="30" text-anchor="middle" fill="#25a478">Correlation window</text>') if show_correlation else ""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 172" width="820" height="172">
      <g font-family="Arial, sans-serif" font-size="15">
        {grid}
        {block}
        <rect x="{blue_x}" y="53" width="{width}" height="58" rx="3"
              fill="none" stroke="#4385ef" stroke-width="2.5"/>
        <rect x="{orange_x}" y="59" width="{width}" height="46" rx="3"
              fill="none" stroke="#e59a35" stroke-width="2.5"/>
        <text x="20" y="145" fill="#4385ef">Feature lookback</text>
        <text x="650" y="145" text-anchor="middle" fill="#e59a35">Delayed lookback</text>
        <path d="M{a} 133 V143 H{b} V133" fill="none" stroke="#8291a6" stroke-width="1.5"/>
        <text x="{(a + b) / 2}" y="163" text-anchor="middle" fill="#8291a6">Lag</text>
      </g>
    </svg>"""
