"""Home screen and navigation cards for the seven app sections."""

from urllib.parse import quote

import streamlit as st


PAGES = ("Strategy", "Backtesting", "Forecasting", "Option pricing", "Correlations", "Plot", "Archive")

# Each illustration shares a viewBox and stroke style so the cards align.
ICONS = {
    "Strategy": """
        <circle cx="44" cy="44" r="31" fill="#dce9ff"/>
        <circle cx="44" cy="44" r="21" fill="#fff"/>
        <circle cx="44" cy="44" r="10" fill="#83adff"/>
        <path d="M44 44 70 18 M62 18h8v8" fill="none"/>
    """,
    "Backtesting": """
        <circle cx="46" cy="45" r="27" fill="#e0eaff"/>
        <path d="M46 28v18l12 8 M18 38l-2-13 13 3" fill="none"/>
        <path d="M19 28A34 34 0 0 1 75 31" fill="none"/>
    """,
    "Option pricing": """
        <path d="M15 28h43l16 16-27 27-32-32z" fill="#dce9ff"/>
        <circle cx="55" cy="39" r="4" fill="#fff"/>
        <path d="m29 43 15 15 M34 37l15 15" fill="none"/>
    """,
    "Forecasting": """
        <path d="M16 17v55h58" fill="none"/>
        <path d="m22 59 14-15 13 8 19-26 6 4v30H22z" fill="#dce9ff" stroke="none"/>
        <path d="m22 59 14-15 13 8 22-30 M60 22h11v11" fill="none"/>
    """,
    "Correlations": """
        <path d="M16 17v55h58 M23 63 70 25" fill="none"/>
        <g fill="#83adff">
          <circle cx="28" cy="54" r="4"/><circle cx="39" cy="56" r="4"/>
          <circle cx="45" cy="39" r="4"/><circle cx="57" cy="43" r="4"/>
          <circle cx="65" cy="25" r="4"/>
        </g>
    """,
    "Plot": """
        <path d="M16 17v55h58" fill="none"/>
        <g fill="#dce9ff"><rect x="24" y="46" width="10" height="26" rx="2"/>
          <rect x="40" y="34" width="10" height="38" rx="2"/>
          <rect x="56" y="21" width="10" height="51" rx="2"/></g>
    """,
    "Archive": """
        <path d="M18 23c9-4 18-3 26 3 8-6 17-7 26-3v40c-10-4-18-3-26 3-8-6-16-7-26-3z" fill="#dce9ff"/>
        <path d="M44 26v40 M25 34c5-1 10 0 14 3 M25 43c5-1 10 0 14 3
                 M50 37c4-3 9-4 14-3 M50 46c4-3 9-4 14-3" fill="none"/>
    """,
}


def select_page(page):
    st.session_state["active_page"] = page


def render_home(title):
    st.title(title)
    st.caption("Choose a workspace to get started.")

    styles = []
    for page, icon in ICONS.items():
        key = page.lower().replace(" ", "_")
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 88 88" '
               f'stroke="#29466f" stroke-width="2.6" stroke-linecap="round" '
               f'stroke-linejoin="round">{icon}</svg>')
        url = quote(svg, safe="")
        styles.append(f"""
        .st-key-card_{key} button::before {{
            content: "";
            display: block;
            width: 82px;
            height: 82px;
            background: center / contain no-repeat url("data:image/svg+xml,{url}");
        }}
        """)
    st.markdown("<style>" + """
        [class*="st-key-card_"] button {
            min-height: 150px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            gap: 9px;
            border-radius: 14px;
        }
        [class*="st-key-card_"] button p { font-size: 1.05rem; font-weight: 600; }
        [class*="st-key-card_"] button:hover { border-color: #648fe2; }
    """ + "".join(styles) + "</style>", unsafe_allow_html=True)

    def card(column, page):
        key = page.lower().replace(" ", "_")
        with column:
            with st.container(key=f"card_{key}"):
                st.button(page, key=f"open_{key}", width="stretch",
                          on_click=select_page, args=(page,))

    for column, page in zip(st.columns(3), PAGES[:3]):
        card(column, page)
    st.write("")
    for column, page in zip(st.columns(4), PAGES[3:]):
        card(column, page)
