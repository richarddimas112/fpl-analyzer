"""
Team Strength Analysis Tab View.
"""

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import textwrap
import plotly.express as px
import plotly.graph_objects as go
from src.processors import calculate_team_strength_analysis, calculate_team_recent_form
from src.api import (
    get_football_data_api_key,
    get_football_data_team_id,
    fetch_football_data_upcoming_matches,
    format_utc_to_wib,
    get_competition_label,
)

def render_tab_team_strength(fpl_data, players_df, fdr_summary, fixtures_data=None, teams_dict=None):
    """
    Renders Tab 3: Comprehensive Premier League Team Strength Analysis.
    Includes:
    1. KPI Summary Cards & Tier Filtering Table
    2. Interactive Bar Chart with customizable comparison metrics
    3. Offensive vs Defensive Quadrant Scatter Plot with Reference Crosshairs & Quadrant Labels
    4. Squad Value vs Points Efficiency Plot
    5. Deep-Dive Club Analysis & Top 5 FPL Assets with Upcoming Fixtures Schedule
    """
    st.subheader("🛡️ Analisis Komprehensif Kekuatan Tim Premier League (Team Strength Analysis)")
    st.write("Modul agregasi statistik 20 klub Premier League: mengevaluasi rata-rata poin FPL pemain, daya gedor ofensif (Gol, xG, xA), soliditas pertahanan (Clean Sheet, xGC, Saves), serta tingkat kemudahan jadwal pertandingan mendatang (FDR).")

    df_teams = calculate_team_strength_analysis(fpl_data, players_df, fdr_summary, fixtures_data)

    if not df_teams.empty:
        # 1. Highlights / Summary KPI Row
        top_strength_team = df_teams.sort_values(by="Indeks Kekuatan", ascending=False).iloc[0]
        top_attack_team = df_teams.sort_values(by="Skor Serangan", ascending=False).iloc[0]
        top_defense_team = df_teams.sort_values(by="Skor Pertahanan", ascending=False).iloc[0]
        easiest_fdr_team = df_teams.sort_values(by="FDR3", ascending=True).iloc[0]
        top_dependency_team = df_teams.sort_values(by="% Poin Top Player", ascending=False).iloc[0]

        tk1, tk2, tk3, tk4, tk5 = st.columns(5)
        with tk1:
            st.metric(
                "👑 Tim Terkuat (Indeks)",
                f"{top_strength_team['Klub']} ({top_strength_team['Indeks Kekuatan']})",
                top_strength_team['Kategori Tim']
            )
        with tk2:
            st.metric(
                "⚔️ Serangan Tertajam",
                f"{top_attack_team['Klub']} ({top_attack_team['xG per Match']:.2f} xG/m)" if pd.notna(top_attack_team['xG per Match']) else f"{top_attack_team['Klub']} (belum ada sampel)",
                f"Skor serangan {top_attack_team['Skor Serangan']:.1f}/100"
            )
        with tk3:
            st.metric(
                "🛡️ Pertahanan Terkokoh",
                f"{top_defense_team['Klub']} ({top_defense_team['Clean Sheet Rate (%)']:.1f}% CS)" if pd.notna(top_defense_team['Clean Sheet Rate (%)']) else f"{top_defense_team['Klub']} (belum ada sampel)",
                f"{top_defense_team['Clean Sheet']} clean sheet · Skor {top_defense_team['Skor Pertahanan']:.1f}/100"
            )
        with tk4:
            st.metric(
                "🗓️ Jadwal Termudah (FDR3)",
                f"{easiest_fdr_team['Klub']} (FDR: {easiest_fdr_team['FDR3']:.2f})",
                f"Lawan: {easiest_fdr_team['Lawan Berikutnya']}"
            )
        with tk5:
            st.metric(
                "🎯 Single-Player Reliance",
                f"{top_dependency_team['Klub']} ({top_dependency_team['% Poin Top Player']}%)",
                f"{top_dependency_team['Top Aset FPL']} (SD: {top_dependency_team['Std Dev Poin Pemain']:.2f})"
            )

        # 2. Controls: Presets, Filter & Sort
        PRESET_TEAM_COLUMNS = {
            "⭐ Komposit & Klasemen": [
                'Klub', 'Indeks Kekuatan', 'Kategori Tim', 'Skor Serangan', 'Skor Pertahanan',
                'Matches Played',
                'Kemudahan Jadwal (%)', 'Rata-rata Poin Pemain', 'Total Poin Skuad', 'Top Aset FPL',
                'Lawan Berikutnya', 'FDR1', 'Nilai Skuad (£m)'
            ],
            "⚔️ Potensi Serangan": [
                'Klub', 'Skor Serangan', 'xG per Match', 'xG per Match (Smoothed)',
                'Gol per Match', 'Gol per Match (Smoothed)', 'Matches Played',
                'Total Gol', 'Total xG', 'Total xA', 'Total xGI',
                'Top Scorer', 'Top Creator', 'Lawan Berikutnya', 'FDR1', 'Indeks Kekuatan'
            ],
            "🛡️ Pertahanan & Kebobolan": [
                'Klub', 'Skor Pertahanan', 'Clean Sheet Rate (%)', 'Clean Sheet', 'Matches Completed',
                'Clean Sheet Rate (Smoothed %)', 'xGC per Match', 'xGC per Match (Smoothed)',
                'Kebobolan per Match', 'Kebobolan per Match (Smoothed)',
                'Kebobolan (GC)', 'Total xGC', 'Total Saves',
                'Lawan Berikutnya', 'FDR1', 'FDR3', 'FDR5', 'Indeks Kekuatan'
            ],
            "🎯 Dependensi & Talisman": [
                'Klub', '% Poin Top Player', 'Status Dependensi', 'Top Aset FPL', 'Top Aset Poin',
                'Std Dev Poin Pemain', 'CV Poin Pemain', 'Rata-rata Poin Pemain', 'Pemain Aktif'
            ],
            "🗓️ Jadwal & Nilai Skuad": [
                'Klub', 'Lawan Berikutnya', 'FDR1', 'FDR3', 'FDR5', 'FDR10',
                'Kemudahan Jadwal (%)', 'Nilai Skuad (£m)', 'Total Poin Skuad', 'Pemain Aktif'
            ],
            "🛠️ Kustom": None
        }

        st.markdown("##### 🔍 Pengaturan Tampilan & Filter Klub")
        c_mode1, c_mode2 = st.columns([3.2, 1.8])
        with c_mode1:
            preset_choice = st.segmented_control(
                "Mode Tampilan Kolom (Presets):",
                options=list(PRESET_TEAM_COLUMNS.keys()),
                default="⭐ Komposit & Klasemen",
                key="team_view_preset_sel"
            )
        with c_mode2:
            team_search = st.text_input("🔍 Cari Nama Klub:", "", placeholder="Misal: Arsenal, Liverpool...", key="team_search_input")

        # Column selection resolution
        available_team_cols = [c for c in df_teams.columns if c not in ['team_id']]
        if preset_choice and preset_choice != "🛠️ Kustom":
            preset_target = PRESET_TEAM_COLUMNS.get(preset_choice, PRESET_TEAM_COLUMNS["⭐ Komposit & Klasemen"])
            selected_team_cols = [c for c in preset_target if c in df_teams.columns]
        else:
            with st.expander("⚙️ Pilih Kolom Kustom yang Ingin Ditampilkan", expanded=True):
                selected_team_cols = st.multiselect(
                    "Pilih kolom data kekuatan tim yang ingin dimunculkan:",
                    options=available_team_cols,
                    default=PRESET_TEAM_COLUMNS["⭐ Komposit & Klasemen"],
                    key="team_table_cols_picker"
                )
            if not selected_team_cols:
                selected_team_cols = [c for c in PRESET_TEAM_COLUMNS["⭐ Komposit & Klasemen"] if c in df_teams.columns]

        if 'Klub' not in selected_team_cols:
            selected_team_cols = ['Klub'] + selected_team_cols

        t_col1, t_col2 = st.columns([1, 1])
        with t_col1:
            tier_filter = st.selectbox(
                "Filter Kategori Kekuatan:",
                options=["Semua Kategori", "🏆 Elite Contender", "🌟 Top Tier Challenger", "⚖️ Mid-Table Stable", "⚠️ Underdogs / Rebuilding"],
                key="team_tier_filter"
            )
        with t_col2:
            sort_col = st.selectbox(
                "Urutkan Berdasarkan:",
                options=[
                    "Indeks Kekuatan", "Rata-rata Poin Pemain", "Std Dev Poin Pemain", "% Poin Top Player", "CV Poin Pemain", "Total Poin Skuad",
                    "Total Gol", "Total xG", "Clean Sheet", "Kebobolan (GC)", "Total xGC", "FDR3", "FDR5", "Kemudahan Jadwal (%)", "Nilai Skuad (£m)"
                ],
                index=0,
                key="team_sort_col"
            )

        filtered_teams = df_teams.copy()
        if team_search:
            filtered_teams = filtered_teams[filtered_teams['Klub'].str.contains(team_search, case=False, na=False)]
        if tier_filter != "Semua Kategori":
            filtered_teams = filtered_teams[filtered_teams['Kategori Tim'] == tier_filter]

        if filtered_teams.empty:
            st.markdown("""
            <div style="background: #f8fafc; border: 2px dashed #cbd5e1; border-radius: 12px; padding: 32px 20px; text-align: center; margin: 16px 0;">
                <span style="font-size: 2.2rem; display: block; margin-bottom: 6px;">🔍</span>
                <h4 style="margin: 0 0 4px 0; color: #0f172a; font-weight: 800;">Tidak Ada Klub yang Sesuai Filter</h4>
                <p style="margin: 0; color: #64748b; font-size: 0.86rem;">Coba reset kata kunci pencarian atau pilih 'Semua Kategori' pada filter di atas.</p>
            </div>
            """, unsafe_allow_html=True)
            return

        is_asc = (sort_col in ["FDR3", "FDR5", "Total xGC", "Kebobolan (GC)", "Kebobolan"])
        filtered_teams = filtered_teams.sort_values(by=sort_col, ascending=is_asc).reset_index(drop=True)

        # 3. Comprehensive Sortable Table with High Data Density & Scannability
        st.markdown("##### 📋 Tabel Agregasi & Pemeringkatan Kekuatan Tim")
        
        # Interactive Table Action Guide & Status Banner
        st.markdown(f"""
        <div style="background: #f8fafc; border: 1.5px solid #e2e8f0; border-left: 4px solid #10b981; border-radius: 8px; padding: 9px 14px; margin-top: 4px; margin-bottom: 10px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 1.05rem;">👆</span>
                <span style="font-size: 0.84rem; color: #1e293b;">
                    <strong>Interaksi Baris:</strong> Klik baris klub mana pun untuk langsung memilih klub tersebut pada visualisasi <strong>Deep-Dive &amp; Starting XI</strong> di bawah.
                </span>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 0.76rem; background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; padding: 2px 8px; border-radius: 6px; font-weight: 600;">
                    Menampilkan {len(filtered_teams)} klub
                </span>
                <span style="font-size: 0.74rem; background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; padding: 2px 8px; border-radius: 6px; font-weight: 700;">
                    📌 Nama Klub Terkunci (Pinned)
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        team_column_config = {
            # Pinned Identity Columns
            "Klub": st.column_config.TextColumn(
                "Klub",
                pinned=True,
                width="medium",
                help="Nama klub Premier League. Kolom terkunci saat scroll horizontal. Klik baris untuk langsung memilih klub pada analisis Deep-Dive di bawah."
            ),
            "Kode": st.column_config.TextColumn("Kode", width="small"),
            "Kategori Tim": st.column_config.TextColumn("Kategori", width="medium"),

            # Visual In-Cell Mini Progress Columns
            "Indeks Kekuatan": st.column_config.ProgressColumn(
                "Indeks Kekuatan",
                help="Indeks Komposit (0 - 100): 20% Serangan, 20% Pertahanan, 15% Rata-rata Poin, 30% Official EPL Strength, 15% Kemudahan FDR.",
                min_value=0,
                max_value=100,
                format="%.1f",
                width="medium"
            ),
            "Skor Serangan": st.column_config.ProgressColumn(
                "Skor Serangan",
                help="Skor ofensif 0-100 berbasis xG dan gol per laga yang dihaluskan ke rata-rata liga (prior 5 laga), agar sampel pendek tidak terlalu ekstrem.",
                min_value=0,
                max_value=100,
                format="%.1f",
                width="medium"
            ),
            "Skor Pertahanan": st.column_config.ProgressColumn(
                "Skor Pertahanan",
                help="Skor komparatif 0-100: 40% xGC/laga, 35% kebobolan/laga, 25% laju clean sheet. Semua laju dihaluskan ke rata-rata liga (prior 5 laga); bukan probabilitas clean sheet.",
                min_value=0,
                max_value=100,
                format="%.1f",
                width="medium"
            ),
            "Kemudahan Jadwal (%)": st.column_config.ProgressColumn(
                "Jadwal (%)",
                help="Rata-rata gabungan Diff Attack dan Diff Defense dari 5 laga mendatang (dinormalisasi 0-100%, tanpa penyesuaian venue).",
                min_value=0,
                max_value=100,
                format="%.1f%%",
                width="medium"
            ),
            "% Poin Top Player": st.column_config.ProgressColumn(
                "% Top Asset",
                help="Persentase total poin tim yang disumbangkan oleh 1 pemain kunci tertinggi (Top Asset FPL).",
                min_value=0,
                max_value=40,
                format="%.1f%%",
                width="small"
            ),

            # Compact Numeric & Detail Columns
            "Rata-rata Poin Pemain": st.column_config.NumberColumn(
                "Rata2 Pts",
                format="%.2f pts",
                width="small",
                help="Rata-rata poin per pemain yang sudah pernah bermain (Menit > 0)"
            ),
            "Rata-rata Poin Skuad": st.column_config.NumberColumn(
                "Rata2 Skuad",
                format="%.1f pts",
                width="small"
            ),
            "Std Dev Poin Pemain": st.column_config.NumberColumn(
                "Std Dev",
                format="%.2f",
                width="small",
                help="Standar deviasi perolehan poin FPL antar pemain aktif. Nilai tinggi mengindikasikan poin terkonsentrasi pada pemain kunci."
            ),
            "CV Poin Pemain": st.column_config.NumberColumn(
                "CV Variasi",
                format="%.2f",
                width="small",
                help="Koefisien Variasi (Std Dev / Rata-rata). Mengukur rasio ketimpangan sebaran poin."
            ),
            "Status Dependensi": st.column_config.TextColumn(
                "Status Dependensi",
                width="medium",
                help="Klasifikasi apakah performa tim ditopang oleh single player (One-Man Team) atau berimbang kolektif."
            ),
            "Total Poin Skuad": st.column_config.NumberColumn("Total Poin", format="%d pts", width="small"),
            "Pemain Aktif": st.column_config.NumberColumn("Aktif", format="%d", width="small"),
            "Total Pemain": st.column_config.NumberColumn("Total Pemain", format="%d", width="small"),
            "Nilai Skuad (£m)": st.column_config.NumberColumn("Nilai Skuad", format="£%.1fm", width="small"),

            # Attacking Metrics
            "Total Gol": st.column_config.NumberColumn("Gol", format="%d", width="small"),
            "Total Asis": st.column_config.NumberColumn("Asis", format="%d", width="small"),
            "Total xG": st.column_config.NumberColumn("Total xG", format="%.2f", width="small"),
            "Total xA": st.column_config.NumberColumn("Total xA", format="%.2f", width="small"),
            "Total xGI": st.column_config.NumberColumn("Total xGI", format="%.2f", width="small"),
            "Top Scorer": st.column_config.TextColumn("Top Scorer", width="medium"),
            "Top Creator": st.column_config.TextColumn("Top Creator", width="medium"),
            "Top Aset FPL": st.column_config.TextColumn("Top Aset FPL", width="medium"),
            "Top Aset Poin": st.column_config.NumberColumn("Pts Aset", format="%d", width="small"),

            # Defensive Metrics
            "Clean Sheet": st.column_config.NumberColumn("Clean Sheet", format="%d", width="small"),
            "Kebobolan (GC)": st.column_config.NumberColumn(
                "Kebobolan (GC)",
                format="%d",
                width="small",
                help="Jumlah total gol yang bersarang ke gawang tim secara aktual (Goals Conceded / GC) musim berjalan."
            ),
            "Kebobolan": st.column_config.NumberColumn(
                "Kebobolan (GC)",
                format="%d",
                width="small",
                help="Jumlah total gol yang bersarang ke gawang tim secara aktual (Goals Conceded / GC) musim berjalan."
            ),
            "Total xGC": st.column_config.NumberColumn("Total xGC", format="%.2f", width="small"),
            "Total Saves": st.column_config.NumberColumn("Saves", format="%d", width="small"),
            "Total BPS": st.column_config.NumberColumn("Total BPS", format="%d", width="small"),

            # Schedule & Difficulty
            "Lawan Berikutnya": st.column_config.TextColumn("Lawan GW", width="small"),
            "FDR1": st.column_config.NumberColumn("FDR1", format="%.1f", width="small", help="Tingkat Kesulitan Lawan GW Terdekat (1 Laga)"),
            "FDR3": st.column_config.NumberColumn("FDR3", format="%.2f", width="small", help="Rata-rata FDR 3 Pertandingan Mendatang"),
            "FDR5": st.column_config.NumberColumn("FDR5", format="%.2f", width="small", help="Rata-rata FDR 5 Pertandingan Mendatang"),
            "FDR10": st.column_config.NumberColumn("FDR10", format="%.2f", width="small", help="Rata-rata FDR 10 Pertandingan Mendatang")
        }

        team_table_event = st.dataframe(
            filtered_teams[selected_team_cols],
            use_container_width=True,
            height=490,
            on_select="rerun",
            selection_mode="single-row",
            key="team_strength_table_selector",
            column_config=team_column_config
        )

        # Detect row selection and update selected club for Deep-Dive view
        if team_table_event and hasattr(team_table_event, "selection") and team_table_event.selection:
            selected_rows = getattr(team_table_event.selection, "rows", [])
            if selected_rows and len(selected_rows) > 0:
                row_idx = selected_rows[0]
                if 0 <= row_idx < len(filtered_teams):
                    clicked_club = filtered_teams.iloc[row_idx]['Klub']
                    st.session_state['selected_deepdive_club'] = clicked_club

        st.caption("💡 *Formula Indeks Kekuatan: 20% Metrik Serangan (xG & Gol) + 20% Pertahanan (xGC, GC, & CS) + 15% Efisiensi Poin Pemain + 30% Official EPL Strength + 15% Kemudahan Jadwal (Diff Attack & Diff Defense 5 Laga).*")

        # 4. Interactive Visualizations & Deep-Dive for Teams
        st.markdown("---")
        st.markdown("##### 📊 Visualisasi Perbandingan & Analisis Klub")

        v_tab4, v_tab6, v_tab1, v_tab2, v_tab3, v_tab5 = st.tabs([
            "🔍 Club Deep Dive",
            "🔥 Form 5 Laga",
            "📊 Team Comparison",
            "⚔️ Attack vs Defense",
            "💰 Squad Value",
            "🎯 Team Dependency"
        ])

        # TAB 1: CUSTOMIZABLE BAR CHART COMPARISON
        with v_tab1:
            st.markdown("###### 📊 Komparasi Antar Klub Berdasarkan Pilihan Metrik")
            
            b_col1, b_col2 = st.columns([2, 1])
            with b_col1:
                chosen_bar_metric = st.selectbox(
                    "Pilih Metrik untuk Komparasi Bar Chart:",
                    options=[
                        "Indeks Kekuatan",
                        "Rata-rata Poin Pemain",
                        "Std Dev Poin Pemain",
                        "% Poin Top Player",
                        "CV Poin Pemain",
                        "Total Poin Skuad",
                        "Total Gol",
                        "Total xG",
                        "Clean Sheet",
                        "Kebobolan (GC)",
                        "Total xA",
                        "Total Saves",
                        "Skor Serangan",
                        "Skor Pertahanan",
                        "Nilai Skuad (£m)"
                    ],
                    index=0,
                    key="team_bar_metric_sel"
                )
            with b_col2:
                sort_bar_order = st.radio(
                    "Urutan Tampilan:",
                    options=["Tertinggi ke Terendah", "Terendah ke Tertinggi"],
                    horizontal=True,
                    key="team_bar_sort_order"
                )

            is_asc_bar = (sort_bar_order == "Terendah ke Tertinggi")
            df_bar_sorted = df_teams.sort_values(by=chosen_bar_metric, ascending=is_asc_bar)

            # Palette selection based on metric type
            if "Pertahanan" in chosen_bar_metric or "Clean" in chosen_bar_metric or "Saves" in chosen_bar_metric:
                c_scale = "Tealgrn"
            elif "Kebobolan" in chosen_bar_metric or "xGC" in chosen_bar_metric:
                c_scale = "Reds"
            elif "Gol" in chosen_bar_metric or "xG" in chosen_bar_metric or "Serangan" in chosen_bar_metric:
                c_scale = "OrRd"
            elif "Nilai" in chosen_bar_metric:
                c_scale = "Purp"
            elif "Dev" in chosen_bar_metric or "Top Player" in chosen_bar_metric or "CV" in chosen_bar_metric:
                c_scale = "Viridis"
            else:
                c_scale = "Blues"

            fig_bar = px.bar(
                df_bar_sorted,
                x=chosen_bar_metric,
                y="Klub",
                orientation='h',
                color=chosen_bar_metric,
                color_continuous_scale=c_scale,
                text=chosen_bar_metric,
                title=f"Perbandingan 20 Tim Premier League: {chosen_bar_metric}"
            )
            fig_bar.update_traces(
                texttemplate='%{text:.2f}' if df_bar_sorted[chosen_bar_metric].dtype == float else '%{text}',
                textposition='outside'
            )
            fig_bar.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#f8fafc",
                font=dict(family="Plus Jakarta Sans", size=12, color="#1e293b"),
                height=560,
                xaxis=dict(gridcolor="#e2e8f0", title=chosen_bar_metric),
                yaxis=dict(gridcolor="#e2e8f0", title="", categoryorder='total ascending' if not is_asc_bar else 'total descending'),
                margin=dict(l=20, r=40, t=50, b=20)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # TAB 2: OFFENSIVE VS DEFENSIVE QUADRANT MATRIX WITH DIVIDER LINES
        with v_tab2:
            st.markdown("###### ⚔️ vs 🛡️ Matriks Kuadran Skor Serangan vs Skor Pertahanan")

            avg_att = float(df_teams['Skor Serangan'].mean())
            avg_def = float(df_teams['Skor Pertahanan'].mean())

            fig_matrix = px.scatter(
                df_teams,
                x="Skor Serangan",
                y="Skor Pertahanan",
                size="Rata-rata Poin Pemain",
                color="Kategori Tim",
                text="Kode",
                hover_name="Klub",
                hover_data=["Indeks Kekuatan", "Total Gol", "Clean Sheet", "Kebobolan (GC)", "Total xG", "Total xGC", "Top Scorer"],
                title="Matriks Skor Serangan vs Skor Pertahanan (Garis Pemisah Kuadran Rata-rata Liga)"
            )
            fig_matrix.update_traces(textposition='top center')

            # 1. Garis Pemisah Kuadran Vertikal (Rata-rata Serangan)
            fig_matrix.add_vline(
                x=avg_att,
                line_dash="dash",
                line_color="#94a3b8",
                line_width=1.5,
                annotation_text=f"Rata-rata Serangan ({avg_att:.1f})",
                annotation_position="top",
                annotation_font=dict(size=11, color="#64748b")
            )

            # 2. Garis Pemisah Kuadran Horizontal (Rata-rata Pertahanan)
            fig_matrix.add_hline(
                y=avg_def,
                line_dash="dash",
                line_color="#94a3b8",
                line_width=1.5,
                annotation_text=f"Rata-rata Pertahanan ({avg_def:.1f})",
                annotation_position="right",
                annotation_font=dict(size=11, color="#64748b")
            )

            # 3. Anotasi Label 4 Kuadran
            min_x, max_x = df_teams['Skor Serangan'].min(), df_teams['Skor Serangan'].max()
            min_y, max_y = df_teams['Skor Pertahanan'].min(), df_teams['Skor Pertahanan'].max()
            pad_x = (max_x - min_x) * 0.08
            pad_y = (max_y - min_y) * 0.08

            fig_matrix.add_annotation(
                x=max_x + pad_x, y=max_y + pad_y,
                text="<b>👑 KUADRAN I: ELITE CONTENDER</b><br><span style='font-size:10px;'>Serangan Mematikan & Pertahanan Kokoh</span>",
                showarrow=False,
                align="right",
                font=dict(size=11, color="#15803d"),
                bgcolor="rgba(240, 253, 244, 0.8)",
                bordercolor="#86efac",
                borderwidth=1,
                borderpad=4
            )
            fig_matrix.add_annotation(
                x=min_x - pad_x, y=max_y + pad_y,
                text="<b>🛡️ KUADRAN II: DEFENSIVE SOLID</b><br><span style='font-size:10px;'>Pertahanan Kuat, Daya Gedor Terbatas</span>",
                showarrow=False,
                align="left",
                font=dict(size=11, color="#0369a1"),
                bgcolor="rgba(240, 249, 255, 0.8)",
                bordercolor="#7dd3fc",
                borderwidth=1,
                borderpad=4
            )
            fig_matrix.add_annotation(
                x=max_x + pad_x, y=min_y - pad_y,
                text="<b>⚔️ KUADRAN IV: ULTRA ATTACKING</b><br><span style='font-size:10px;'>Serangan Tajam, Pertahanan Terbuka</span>",
                showarrow=False,
                align="right",
                font=dict(size=11, color="#b45309"),
                bgcolor="rgba(254, 243, 199, 0.8)",
                bordercolor="#fde68a",
                borderwidth=1,
                borderpad=4
            )
            fig_matrix.add_annotation(
                x=min_x - pad_x, y=min_y - pad_y,
                text="<b>⚠️ KUADRAN III: REBUILDING / LOW</b><br><span style='font-size:10px;'>Produktivitas Rendah & Rentan Kebobolan</span>",
                showarrow=False,
                align="left",
                font=dict(size=11, color="#b91c1c"),
                bgcolor="rgba(254, 242, 242, 0.8)",
                bordercolor="#fca5a5",
                borderwidth=1,
                borderpad=4
            )

            fig_matrix.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#f8fafc",
                font=dict(family="Plus Jakarta Sans", size=12, color="#1e293b"),
                height=560,
                xaxis=dict(gridcolor="#e2e8f0", title="Skor Serangan (Ofensif)"),
                yaxis=dict(gridcolor="#e2e8f0", title="Skor Pertahanan (Defensif)"),
                legend=dict(bordercolor="#e2e8f0", borderwidth=1)
            )
            st.plotly_chart(fig_matrix, use_container_width=True)
            st.caption("💡 *Garis putus-putus abu-abu membagi kuadran berdasarkan nilai rata-rata liga untuk Skor Serangan dan Skor Pertahanan.*")

        # TAB 3: SQUAD VALUE EFFICIENCY PLOT
        with v_tab3:
            fig_val = px.scatter(
                df_teams,
                x="Nilai Skuad (£m)",
                y="Total Poin Skuad",
                color="Kategori Tim",
                text="Kode",
                hover_name="Klub",
                hover_data=["Indeks Kekuatan", "Rata-rata Poin Pemain", "Pemain Aktif"],
                trendline="ols",
                title="Analisis Efisiensi Nilai Skuad (£m) vs Total Poin Skuad"
            )
            fig_val.update_traces(textposition='top center')
            fig_val.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#f8fafc",
                font=dict(family="Plus Jakarta Sans", size=12, color="#1e293b"),
                height=520,
                xaxis=dict(gridcolor="#e2e8f0", title="Total Nilai Skuad (£m)"),
                yaxis=dict(gridcolor="#e2e8f0", title="Total Poin Skuad")
            )
            st.plotly_chart(fig_val, use_container_width=True)
            st.caption("💡 *Tim di atas garis tren regresi OLS menghasilkan poin lebih tinggi dari nilai harga skuad mereka (Value for Money tinggi).*")

        # TAB 4: DEEP-DIVE ANALISIS KLUB & TOP ASET FPL
        with v_tab4:
            st.markdown("###### 🔍 Deep-Dive Analisis Profil Klub & Top Aset FPL Utama")
            
            club_names = sorted(df_teams['Klub'].unique().tolist())
            
            # Default selection synced with row clicks on main table
            active_club = st.session_state.get('selected_deepdive_club')
            if active_club in club_names:
                default_club_idx = club_names.index(active_club)
            else:
                default_club_idx = 0
                for idx, cname in enumerate(club_names):
                    if cname in ["Arsenal", "Liverpool", "Manchester City"]:
                        default_club_idx = idx
                        break

            selected_club = st.selectbox(
                "Pilih Klub Premier League yang Ingin Dianalisis Secara Mendalam:",
                options=club_names,
                index=default_club_idx,
                key=f"team_deepdive_selector_{st.session_state.get('selected_deepdive_club', 'init')}"
            )
            st.session_state['selected_deepdive_club'] = selected_club

            c_info = df_teams[df_teams['Klub'] == selected_club].iloc[0]
            t_id = c_info.get('team_id')

            # Display Club Profile Card & Metrics
            st.markdown(f"""
            <div style="padding: 16px 20px; background-color: #f8fafc; border-left: 5px solid #2563eb; border-radius: 10px; margin-bottom: 16px; border-top: 1px solid #e2e8f0; border-right: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                    <div>
                        <h3 style="margin: 0; color: #0f172a; font-size: 1.35rem; font-weight: 800;">{c_info['Klub']} ({c_info['Kode']})</h3>
                        <p style="margin: 3px 0 0 0; color: #64748b; font-size: 0.9rem;">Kategori: <strong style="color: #1e40af;">{c_info['Kategori Tim']}</strong> · Lawan GW Berikutnya: <strong>{c_info['Lawan Berikutnya']}</strong></p>
                    </div>
                    <div style="background-color: #eff6ff; border: 1px solid #bfdbfe; padding: 6px 14px; border-radius: 20px; font-weight: 700; color: #1d4ed8; font-size: 0.92rem;">
                        Indeks Kekuatan: {c_info['Indeks Kekuatan']}/100
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Metrics Row 1
            dd1, dd2, dd3, dd4 = st.columns(4)
            with dd1:
                st.metric("Indeks Kekuatan", f"{c_info['Indeks Kekuatan']:.1f}", c_info['Kategori Tim'])
            with dd2:
                st.metric("Skor Serangan", f"{c_info['Skor Serangan']:.1f}", f"{c_info['Total Gol']} Gol · {c_info['Total xG']:.1f} xG")
            with dd3:
                st.metric("Skor Pertahanan", f"{c_info['Skor Pertahanan']:.1f}", f"{c_info['Clean Sheet']} CS · {c_info.get('Kebobolan (GC)', 0)} GC · {c_info['Total xGC']:.1f} xGC")
            with dd4:
                st.metric("FDR3 (3 Laga)", f"{c_info['FDR3']:.2f}", f"Lawan: {c_info['Lawan Berikutnya']}")

            # Metrics Row 2
            dd5, dd6, dd7, dd8 = st.columns(4)
            with dd5:
                st.metric("Total Poin Skuad", f"{c_info['Total Poin Skuad']} pts", f"{c_info['Pemain Aktif']} Pemain Aktif")
            with dd6:
                st.metric("Rata-rata Poin Pemain", f"{c_info['Rata-rata Poin Pemain']:.2f} pts", f"Skuad: {c_info['Rata-rata Poin Skuad']:.1f} pts")
            with dd7:
                st.metric("Nilai Skuad (£m)", f"£{c_info['Nilai Skuad (£m)']:.1f}m", f"BPS: {c_info['Total BPS']}")
            with dd8:
                st.metric("Total Saves Kiper", f"{c_info['Total Saves']} Saves", f"xGI: {c_info['Total xGI']:.1f}")

            st.markdown("---")

            # TOP 5 FPL ASSETS FOR THIS CLUB
            st.markdown(f"##### ⭐ Top 5 Aset Utama FPL: **{selected_club}**")
            
            # Filter players for this club
            if 'team' in players_df.columns and t_id is not None:
                club_players = players_df[players_df['team'] == t_id].copy()
            else:
                club_players = players_df[players_df['Klub'] == selected_club].copy()

            if not club_players.empty:
                # Rank top 5 players by Total Poin, xPoin, and Form
                top_5_assets = club_players.sort_values(by=['Total Poin', 'xPoin'], ascending=False).head(5)

                top_asset_cols = [
                    'Nama Pemain', 'Posisi', 'Harga (£m)', 'Total Poin', 'xPoin', 'Form',
                    'xG', 'xA', 'Avg Mins (L5M)', '% Ownership', 'Status', 'Peluang Main GW (%)'
                ]

                # Ensure all columns exist
                valid_top_cols = [c for c in top_asset_cols if c in top_5_assets.columns]

                st.dataframe(
                    top_5_assets[valid_top_cols],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Nama Pemain": st.column_config.TextColumn("Nama Pemain", pinned=True, width="medium"),
                        "Posisi": st.column_config.TextColumn("Posisi", width="small"),
                        "Harga (£m)": st.column_config.NumberColumn("Harga", format="£%.1fm", width="small"),
                        "Total Poin": st.column_config.NumberColumn("Total Pts", format="%d pts", width="small"),
                        "xPoin": st.column_config.ProgressColumn(
                            "xPoin",
                            min_value=0.0,
                            max_value=12.0,
                            format="%.2f",
                            width="medium",
                            help="Prediksi poin Gameweek berikutnya."
                        ),
                        "Form": st.column_config.ProgressColumn(
                            "Form",
                            min_value=0.0,
                            max_value=12.0,
                            format="%.1f",
                            width="medium",
                            help="Rata-rata poin per laga dalam 30 hari terakhir."
                        ),
                        "% Ownership": st.column_config.ProgressColumn(
                            "Kepemilikan",
                            min_value=0.0,
                            max_value=100.0,
                            format="%.1f%%",
                            width="medium",
                            help="Persentase kepemilikan manajer FPL secara global."
                        ),
                        "Peluang Main GW (%)": st.column_config.ProgressColumn(
                            "Peluang Main",
                            min_value=0,
                            max_value=100,
                            format="%d%%",
                            width="small"
                        ),
                        "xG": st.column_config.NumberColumn("xG", format="%.2f", width="small"),
                        "xA": st.column_config.NumberColumn("xA", format="%.2f", width="small"),
                        "Avg Mins (L5M)": st.column_config.NumberColumn("Mins L5M", format="%.0f'", width="small"),
                        "Status": st.column_config.TextColumn("Status", width="small")
                    }
                )
            else:
                st.info(f"Belum ada data pemain untuk klub {selected_club}.")

            st.markdown("---")

            # STARTING XI FORMATION & TOP HIGHLIGHTS (TOP L5M)
            st.markdown(f"##### 🏟️ Formasi Starting XI & Sorotan Metrik Utama: **{selected_club}**")
            st.caption("Menampilkan 11 pemain dengan **menit bermain tertinggi dalam 5 laga terakhir (Avg Mins L5M)**. Jika menit bermain sama, diurutkan berdasarkan **Total Poin tertinggi** (posisi fleksibel mengikuti rotasi manajer, FWD dapat bernilai 0).")

            if not club_players.empty:
                # 1. Formation Selection & Resolution
                f_ctrl1, f_ctrl2 = st.columns([2, 1])
                with f_ctrl1:
                    formation_mode = st.selectbox(
                        "Pilihan Pola Formasi:",
                        options=[
                            "⚡ Top 11 L5M (Rekomendasi Manajer & Rotasi Nyata)",
                            "4-3-3", "4-4-2", "3-5-2", "3-4-3", "4-5-1", "5-3-2", "5-4-1", "5-2-3"
                        ],
                        index=0,
                        key=f"form_mode_{selected_club}"
                    )

                sort_order_cols = ['Avg Mins (L5M)', 'Total Poin', 'Menit Bermain', 'xPoin']
                
                # Check for available GKPs
                gkps_all = club_players[club_players['Posisi'].isin(['GK', 'GKP'])].sort_values(
                    by=sort_order_cols, ascending=[False, False, False, False]
                )
                top_gkp = gkps_all.head(1) if not gkps_all.empty else pd.DataFrame()
                
                # Outfield players (all except top GKP)
                outfield_all = club_players[~club_players.index.isin(top_gkp.index if not top_gkp.empty else [])].sort_values(
                    by=sort_order_cols, ascending=[False, False, False, False]
                )

                valid_formations = {
                    '4-3-3': (4, 3, 3),
                    '4-4-2': (4, 4, 2),
                    '3-5-2': (3, 5, 2),
                    '3-4-3': (3, 4, 3),
                    '4-5-1': (4, 5, 1),
                    '5-3-2': (5, 3, 2),
                    '5-4-1': (5, 4, 1),
                    '5-2-3': (5, 2, 3),
                }

                chosen_form_name = None
                best_selection = None

                if formation_mode.startswith("⚡"):
                    # Pure top 10 outfield players by L5M, tiebreaker Total Poin
                    top_10_outfield = outfield_all.head(10)
                    sel_defs = top_10_outfield[top_10_outfield['Posisi'] == 'DEF']
                    sel_mids = top_10_outfield[top_10_outfield['Posisi'] == 'MID']
                    sel_fwds = top_10_outfield[top_10_outfield['Posisi'] == 'FWD']

                    chosen_form_name = f"{len(sel_defs)}-{len(sel_mids)}-{len(sel_fwds)}"
                    best_selection = {
                        'GKP': top_gkp,
                        'DEF': sel_defs,
                        'MID': sel_mids,
                        'FWD': sel_fwds
                    }
                else:
                    # Specific formation preset requested
                    n_def, n_mid, n_fwd = valid_formations.get(formation_mode, (4, 4, 2))
                    defs_pool = outfield_all[outfield_all['Posisi'] == 'DEF']
                    mids_pool = outfield_all[outfield_all['Posisi'] == 'MID']
                    fwds_pool = outfield_all[outfield_all['Posisi'] == 'FWD']

                    sel_defs = defs_pool.head(n_def)
                    sel_mids = mids_pool.head(n_mid)
                    sel_fwds = fwds_pool.head(n_fwd)

                    # If some positions don't have enough players (e.g. 0 FWD), backfill from remaining top outfield
                    already_selected_idx = pd.concat([sel_defs, sel_mids, sel_fwds]).index if not (sel_defs.empty and sel_mids.empty and sel_fwds.empty) else []
                    remaining_slots = 10 - len(already_selected_idx)
                    
                    if remaining_slots > 0:
                        backfill = outfield_all[~outfield_all.index.isin(already_selected_idx)].head(remaining_slots)
                        sel_defs = pd.concat([sel_defs, backfill[backfill['Posisi'] == 'DEF']])
                        sel_mids = pd.concat([sel_mids, backfill[backfill['Posisi'] == 'MID']])
                        sel_fwds = pd.concat([sel_fwds, backfill[backfill['Posisi'] == 'FWD']])

                    chosen_form_name = f"{len(sel_defs)}-{len(sel_mids)}-{len(sel_fwds)} ({formation_mode})"
                    best_selection = {
                        'GKP': top_gkp,
                        'DEF': sel_defs,
                        'MID': sel_mids,
                        'FWD': sel_fwds
                    }

                xi_df = pd.concat([
                    best_selection['GKP'],
                    best_selection['DEF'],
                    best_selection['MID'],
                    best_selection['FWD']
                ]).reset_index(drop=True)

                with f_ctrl2:
                    avg_xi_mins = xi_df['Avg Mins (L5M)'].mean() if not xi_df.empty else 0.0
                    tot_xi_xpts = xi_df['xPoin'].sum() if 'xPoin' in xi_df.columns else 0.0
                    st.metric(
                        f"Formasi: {chosen_form_name}",
                        f"⏱️ {avg_xi_mins:.1f} m / pemain",
                        f"Total xPoin: {tot_xi_xpts:.1f} pts"
                    )

                # 2. TOP 6 HIGHLIGHT CARDS FROM THE 11 STARTING PLAYERS
                st.markdown("###### 🌟 Sorotan Metrik Unggulan dari 11 Pemain Starting XI:")

                # Helper to safely extract top player for a metric
                def get_top_stat_player(df_source, sort_by_cols, default_val=0.0):
                    if df_source.empty:
                        return {"Nama": "-", "Nilai": default_val, "Pos": "-", "Sub": "-"}
                    for c in sort_by_cols:
                        if c not in df_source.columns:
                            df_source[c] = default_val
                    sorted_p = df_source.sort_values(by=sort_by_cols, ascending=False).iloc[0]
                    return sorted_p

                top_inf = get_top_stat_player(xi_df, ['Influence', 'Avg Mins (L5M)'])
                top_thr = get_top_stat_player(xi_df, ['Threat', 'Avg Mins (L5M)'])
                top_cre = get_top_stat_player(xi_df, ['Creativity', 'Avg Mins (L5M)'])
                top_def = get_top_stat_player(xi_df, ['Defensive Contribution', 'Tackles', 'Avg Mins (L5M)'])
                top_gol = get_top_stat_player(xi_df, ['Gol', 'xG', 'Avg Mins (L5M)'])
                top_asi = get_top_stat_player(xi_df, ['Asis', 'xA', 'Avg Mins (L5M)'])

                hc1, hc2, hc3, hc4, hc5, hc6 = st.columns(6)
                with hc1:
                    st.markdown(textwrap.dedent(f"""
                        <div style="padding: 12px; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; text-align: center;">
                            <div style="font-size: 0.78rem; font-weight: 700; color: #166534; text-transform: uppercase;">⚡ Top Influence</div>
                            <div style="font-size: 1.05rem; font-weight: 800; color: #0f172a; margin: 4px 0 2px 0;">{top_inf.get('Nama Pemain', '-')}</div>
                            <div style="font-size: 0.88rem; font-weight: 700; color: #15803d;">{float(top_inf.get('Influence', 0.0)):.1f}</div>
                            <div style="font-size: 0.75rem; color: #64748b;">Pos: {top_inf.get('Posisi', '-')} · L5M: {float(top_inf.get('Avg Mins (L5M)', 0)):.0f}m</div>
                        </div>
                    """).strip(), unsafe_allow_html=True)

                with hc2:
                    st.markdown(textwrap.dedent(f"""
                        <div style="padding: 12px; background: #fef2f2; border: 1px solid #fecaca; border-radius: 8px; text-align: center;">
                            <div style="font-size: 0.78rem; font-weight: 700; color: #991b1b; text-transform: uppercase;">🎯 Top Threat</div>
                            <div style="font-size: 1.05rem; font-weight: 800; color: #0f172a; margin: 4px 0 2px 0;">{top_thr.get('Nama Pemain', '-')}</div>
                            <div style="font-size: 0.88rem; font-weight: 700; color: #b91c1c;">{float(top_thr.get('Threat', 0.0)):.1f}</div>
                            <div style="font-size: 0.75rem; color: #64748b;">xG: {float(top_thr.get('xG', 0.0)):.2f} · Pos: {top_thr.get('Posisi', '-')}</div>
                        </div>
                    """).strip(), unsafe_allow_html=True)

                with hc3:
                    st.markdown(textwrap.dedent(f"""
                        <div style="padding: 12px; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; text-align: center;">
                            <div style="font-size: 0.78rem; font-weight: 700; color: #1e40af; text-transform: uppercase;">🪄 Top Creativity</div>
                            <div style="font-size: 1.05rem; font-weight: 800; color: #0f172a; margin: 4px 0 2px 0;">{top_cre.get('Nama Pemain', '-')}</div>
                            <div style="font-size: 0.88rem; font-weight: 700; color: #2563eb;">{float(top_cre.get('Creativity', 0.0)):.1f}</div>
                            <div style="font-size: 0.75rem; color: #64748b;">xA: {float(top_cre.get('xA', 0.0)):.2f} · Pos: {top_cre.get('Posisi', '-')}</div>
                        </div>
                    """).strip(), unsafe_allow_html=True)

                with hc4:
                    tackles_cnt = int(top_def.get('Tackles', 0) or 0)
                    st.markdown(textwrap.dedent(f"""
                        <div style="padding: 12px; background: #fdf4ff; border: 1px solid #f5d0fe; border-radius: 8px; text-align: center;">
                            <div style="font-size: 0.78rem; font-weight: 700; color: #86198f; text-transform: uppercase;">🛡️ Top Def Contrib</div>
                            <div style="font-size: 1.05rem; font-weight: 800; color: #0f172a; margin: 4px 0 2px 0;">{top_def.get('Nama Pemain', '-')}</div>
                            <div style="font-size: 0.88rem; font-weight: 700; color: #a21caf;">{float(top_def.get('Defensive Contribution', 0.0)):.1f} DC</div>
                            <div style="font-size: 0.75rem; color: #64748b;">Tekel: {tackles_cnt} · Pos: {top_def.get('Posisi', '-')}</div>
                        </div>
                    """).strip(), unsafe_allow_html=True)

                with hc5:
                    st.markdown(textwrap.dedent(f"""
                        <div style="padding: 12px; background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; text-align: center;">
                            <div style="font-size: 0.78rem; font-weight: 700; color: #92400e; text-transform: uppercase;">⚽ Top Gol (XI)</div>
                            <div style="font-size: 1.05rem; font-weight: 800; color: #0f172a; margin: 4px 0 2px 0;">{top_gol.get('Nama Pemain', '-')}</div>
                            <div style="font-size: 0.88rem; font-weight: 700; color: #b45309;">{int(top_gol.get('Gol', 0))} Gol</div>
                            <div style="font-size: 0.75rem; color: #64748b;">xG: {float(top_gol.get('xG', 0.0)):.2f} · {float(top_gol.get('Avg Mins (L5M)', 0)):.0f}m</div>
                        </div>
                    """).strip(), unsafe_allow_html=True)

                with hc6:
                    st.markdown(textwrap.dedent(f"""
                        <div style="padding: 12px; background: #faf5ff; border: 1px solid #e9d5ff; border-radius: 8px; text-align: center;">
                            <div style="font-size: 0.78rem; font-weight: 700; color: #6b21a8; text-transform: uppercase;">🅰️ Top Asis (XI)</div>
                            <div style="font-size: 1.05rem; font-weight: 800; color: #0f172a; margin: 4px 0 2px 0;">{top_asi.get('Nama Pemain', '-')}</div>
                            <div style="font-size: 0.88rem; font-weight: 700; color: #7e22ce;">{int(top_asi.get('Asis', 0))} Asis</div>
                            <div style="font-size: 0.75rem; color: #64748b;">xA: {float(top_asi.get('xA', 0.0)):.2f} · {float(top_asi.get('Avg Mins (L5M)', 0)):.0f}m</div>
                        </div>
                    """).strip(), unsafe_allow_html=True)

                # 3. PITCH / LAPANGAN VISUALIZATION
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("###### ⚽ Visualisasi Lapangan Formasi Starting XI:")

                # Helper to format player card for pitch
                def render_pitch_player_card(p_row):
                    pos = str(p_row.get('Posisi', '-'))
                    name = str(p_row.get('Nama Pemain', '-'))
                    mins = float(p_row.get('Avg Mins (L5M)', 0.0))
                    xpts = float(p_row.get('xPoin', 0.0))
                    pts = int(p_row.get('Total Poin', 0))

                    # Badge color by position
                    badge_bg = "#3b82f6"
                    if pos in ['GK', 'GKP']:
                        badge_bg = "#f59e0b"
                    elif pos == 'MID':
                        badge_bg = "#10b981"
                    elif pos == 'FWD':
                        badge_bg = "#ef4444"

                    return (
                        f'<div class="player-card">'
                        f'<div class="pos-badge" style="background-color: {badge_bg};">{pos}</div>'
                        f'<div class="player-name" title="{name}">{name}</div>'
                        f'<div class="mins-badge">⏱️ {mins:.0f}m (L5M)</div>'
                        f'<div class="stats-row">'
                        f'<span>xP: <strong>{xpts:.1f}</strong></span>'
                        f'<span>Pts: <strong>{pts}</strong></span>'
                        f'</div>'
                        f'</div>'
                    )

                # Pitch Rows Generation
                fwd_cards = "".join([render_pitch_player_card(r) for _, r in best_selection['FWD'].iterrows()]) if not best_selection['FWD'].empty else ""
                mid_cards = "".join([render_pitch_player_card(r) for _, r in best_selection['MID'].iterrows()]) if not best_selection['MID'].empty else ""
                def_cards = "".join([render_pitch_player_card(r) for _, r in best_selection['DEF'].iterrows()]) if not best_selection['DEF'].empty else ""
                gkp_cards = "".join([render_pitch_player_card(r) for _, r in best_selection['GKP'].iterrows()]) if not best_selection['GKP'].empty else ""

                fwd_row_html = f'<div class="row-players">{fwd_cards}</div>' if fwd_cards else ''
                mid_row_html = f'<div class="row-players">{mid_cards}</div>' if mid_cards else ''
                def_row_html = f'<div class="row-players">{def_cards}</div>' if def_cards else ''
                gkp_row_html = f'<div class="row-players">{gkp_cards}</div>' if gkp_cards else ''

                pitch_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
    * {{
        box-sizing: border-box;
        margin: 0;
        padding: 0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    body {{
        background: transparent;
        padding: 4px;
        display: flex;
        justify-content: center;
    }}
    .pitch-container {{
        width: 100%;
        max-width: 860px;
        background: linear-gradient(180deg, #15803d 0%, #166534 50%, #14532d 100%);
        border-radius: 16px;
        padding: 20px 14px;
        border: 3px solid #e2e8f0;
        box-shadow: inset 0 0 50px rgba(0,0,0,0.35), 0 8px 20px rgba(0,0,0,0.12);
        position: relative;
        overflow: hidden;
    }}
    /* Pitch markings */
    .pitch-line-top {{
        border-bottom: 2px dashed rgba(255,255,255,0.45);
        margin-bottom: 14px;
        padding-bottom: 4px;
        text-align: center;
    }}
    .pitch-line-mid {{
        position: relative;
        margin: 12px 0;
        display: flex;
        justify-content: center;
        align-items: center;
    }}
    .center-line {{
        width: 100%;
        border-top: 1.5px solid rgba(255,255,255,0.4);
        position: absolute;
        top: 50%;
        left: 0;
    }}
    .center-circle {{
        width: 80px;
        height: 80px;
        border: 1.5px solid rgba(255,255,255,0.35);
        border-radius: 50%;
        position: relative;
        z-index: 1;
    }}
    .pitch-line-bot {{
        border-top: 2px solid rgba(255,255,255,0.45);
        margin-top: 14px;
        padding-top: 8px;
        text-align: center;
    }}
    .zone-label {{
        color: rgba(255,255,255,0.75);
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}
    .row-players {{
        display: flex;
        justify-content: center;
        align-items: center;
        flex-wrap: wrap;
        margin: 8px 0;
        position: relative;
        z-index: 2;
    }}
    .player-card {{
        background: rgba(255, 255, 255, 0.96);
        border-radius: 10px;
        padding: 8px 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.22);
        border: 1.5px solid #ffffff;
        text-align: center;
        min-width: 110px;
        max-width: 135px;
        margin: 5px 6px;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    .player-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.3);
    }}
    .pos-badge {{
        display: inline-block;
        color: #ffffff;
        font-size: 0.65rem;
        font-weight: 800;
        padding: 2px 6px;
        border-radius: 4px;
        text-transform: uppercase;
        margin-bottom: 3px;
    }}
    .player-name {{
        font-weight: 800;
        font-size: 0.86rem;
        color: #0f172a;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .mins-badge {{
        background-color: #f1f5f9;
        border-radius: 4px;
        padding: 2px 4px;
        margin: 3px 0;
        font-size: 0.72rem;
        font-weight: 700;
        color: #334155;
    }}
    .stats-row {{
        display: flex;
        justify-content: space-between;
        font-size: 0.68rem;
        color: #64748b;
        margin-top: 2px;
    }}
</style>
</head>
<body>
<div class="pitch-container">
    <div class="pitch-line-top">
        <span class="zone-label">⚔️ Area Serangan Lawan</span>
    </div>

    <!-- FWD ROW -->
    {fwd_row_html}

    <!-- MIDFIELD -->
    {mid_row_html}

    <!-- DEF ROW -->
    {def_row_html}

    <!-- GK ROW -->
    {gkp_row_html}

    <div class="pitch-line-bot">
        <span class="zone-label">🛡️ Gawang & Pertahanan Sendiri</span>
    </div>
</div>
</body>
</html>"""

                components.html(pitch_html, height=560, scrolling=False)

                # 4. Starting XI Detailed Data Table Expander
                with st.expander("📋 Lihat Tabel Rincian Statistik Lengkap 11 Pemain Starting XI", expanded=False):
                    xi_table_cols = [
                        'Nama Pemain', 'Posisi', 'Harga (£m)', 'Avg Mins (L5M)', 'Total Poin', 'xPoin', 'Form', '% Ownership',
                        'Gol', 'Asis', 'xG', 'xA', 'Influence', 'Threat', 'Creativity',
                        'Defensive Contribution', 'Tackles', 'Clearances', 'Recoveries'
                    ]
                    valid_xi_cols = [c for c in xi_table_cols if c in xi_df.columns]
                    st.dataframe(
                        xi_df[valid_xi_cols],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Nama Pemain": st.column_config.TextColumn("Nama Pemain", pinned=True, width="medium"),
                            "Posisi": st.column_config.TextColumn("Posisi", width="small"),
                            "Harga (£m)": st.column_config.NumberColumn("Harga", format="£%.1fm", width="small"),
                            "Avg Mins (L5M)": st.column_config.NumberColumn("Mins L5M", format="%.0f'", width="small"),
                            "Total Poin": st.column_config.NumberColumn("Total Pts", format="%d pts", width="small"),
                            "xPoin": st.column_config.ProgressColumn(
                                "xPoin",
                                min_value=0.0,
                                max_value=12.0,
                                format="%.2f",
                                width="medium"
                            ),
                            "Form": st.column_config.ProgressColumn(
                                "Form",
                                min_value=0.0,
                                max_value=12.0,
                                format="%.1f",
                                width="medium"
                            ),
                            "% Ownership": st.column_config.ProgressColumn(
                                "Kepemilikan",
                                min_value=0.0,
                                max_value=100.0,
                                format="%.1f%%",
                                width="medium"
                            ),
                            "Gol": st.column_config.NumberColumn("Gol", format="%d", width="small"),
                            "Asis": st.column_config.NumberColumn("Asis", format="%d", width="small"),
                            "xG": st.column_config.NumberColumn("xG", format="%.2f", width="small"),
                            "xA": st.column_config.NumberColumn("xA", format="%.2f", width="small"),
                            "Influence": st.column_config.NumberColumn("Influence", format="%.1f", width="small"),
                            "Threat": st.column_config.NumberColumn("Threat", format="%.1f", width="small"),
                            "Creativity": st.column_config.NumberColumn("Creativity", format="%.1f", width="small"),
                            "Defensive Contribution": st.column_config.NumberColumn("Def Contrib", format="%.1f", width="small"),
                            "Tackles": st.column_config.NumberColumn("Tackles", format="%d", width="small"),
                            "Clearances": st.column_config.NumberColumn("Clearances", format="%d", width="small"),
                            "Recoveries": st.column_config.NumberColumn("Recoveries", format="%d", width="small")
                        }
                    )
            else:
                st.info(f"Belum ada data pemain untuk membentuk formasi {selected_club}.")

            st.markdown("---")

            # Extract fixtures and team/player mappings
            raw_fixtures = fixtures_data or []
            if not raw_fixtures and isinstance(fpl_data, dict):
                raw_fixtures = fpl_data.get('fixtures', [])

            club_t_map = teams_dict or {t['id']: t['name'] for t in fpl_data.get('teams', [])} if fpl_data else {}
            
            player_web_names = {}
            if fpl_data and 'elements' in fpl_data:
                player_web_names = {p['id']: p.get('web_name', p.get('first_name', '')) for p in fpl_data['elements']}
            elif not players_df.empty and 'id' in players_df.columns:
                player_web_names = dict(zip(players_df['id'], players_df['Nama Pemain']))

            # 1. PAST MATCH RESULTS FOR THIS CLUB
            st.markdown(f"##### 📜 Hasil Pertandingan Sebelumnya (Match Results): **{selected_club}**")
            st.caption(f"Daftar pertandingan resmi Premier League yang telah selesai dimainkan oleh **{selected_club}** musim ini, dilengkapi skor akhir, pencetak gol, asis, dan poin bonus.")

            past_matches_list = []
            if raw_fixtures and t_id is not None:
                for fx in raw_fixtures:
                    is_played = bool(fx.get('finished') or fx.get('finished_provisional'))
                    if is_played:
                        h_id = fx.get('team_h')
                        a_id = fx.get('team_a')
                        if h_id == t_id or a_id == t_id:
                            is_home = (h_id == t_id)
                            opp_id = a_id if is_home else h_id
                            opp_name = club_t_map.get(opp_id, f"Team {opp_id}")
                            t_score = fx.get('team_h_score', 0) if is_home else fx.get('team_a_score', 0)
                            o_score = fx.get('team_a_score', 0) if is_home else fx.get('team_h_score', 0)
                            t_score = 0 if t_score is None else int(t_score)
                            o_score = 0 if o_score is None else int(o_score)
                            
                            gw = fx.get('event', '-')
                            kickoff = fx.get('kickoff_time', '')
                            kickoff_str = kickoff[:10] if kickoff else '-'

                            # Outcome
                            if t_score > o_score:
                                outcome = "🟢 Menang (W)"
                                res_code = "W"
                            elif t_score == o_score:
                                outcome = "🟡 Seri (D)"
                                res_code = "D"
                            else:
                                outcome = "🔴 Kalah (L)"
                                res_code = "L"

                            # Stats (Scorers, Assists, Bonus) for this team
                            scorers = []
                            assisters = []
                            bonuses = []
                            for st_item in fx.get('stats', []):
                                ident = st_item.get('identifier')
                                target_list = st_item.get('h' if is_home else 'a', [])
                                if ident == 'goals_scored':
                                    for s in target_list:
                                        pname = player_web_names.get(s.get('element'), f"Player #{s.get('element')}")
                                        qty = s.get('value', 1)
                                        scorers.append(f"{pname} ({qty})" if qty > 1 else pname)
                                elif ident == 'assists':
                                    for a in target_list:
                                        pname = player_web_names.get(a.get('element'), f"Player #{a.get('element')}")
                                        qty = a.get('value', 1)
                                        assisters.append(f"{pname} ({qty})" if qty > 1 else pname)
                                elif ident == 'bonus':
                                    for b in target_list:
                                        pname = player_web_names.get(b.get('element'), f"Player #{b.get('element')}")
                                        bonuses.append(f"{pname} (+{b.get('value', 1)})")

                            past_matches_list.append({
                                'event_num': int(fx.get('event', 0)) if isinstance(fx.get('event'), (int, float)) else 0,
                                'Gameweek': f"GW {gw}",
                                'Tanggal': kickoff_str,
                                'Lawan': opp_name,
                                'Lokasi': '🏠 Kandang' if is_home else '✈️ Tandang',
                                'Skor Akhir': f"{t_score} - {o_score}",
                                'Hasil': outcome,
                                'res_code': res_code,
                                'Gol Masuk': t_score,
                                'Kebobolan': o_score,
                                'Pencetak Gol': ', '.join(scorers) if scorers else '-',
                                'Pemberi Asis': ', '.join(assisters) if assisters else '-',
                                'Bonus BPS': ', '.join(bonuses) if bonuses else '-'
                            })

            if past_matches_list:
                df_past = pd.DataFrame(past_matches_list).sort_values(by='event_num', ascending=True)

                # Form & Summary Stats
                total_played = len(df_past)
                wins = len(df_past[df_past['res_code'] == 'W'])
                draws = len(df_past[df_past['res_code'] == 'D'])
                losses = len(df_past[df_past['res_code'] == 'L'])
                total_gf = int(df_past['Gol Masuk'].sum())
                total_ga = int(df_past['Kebobolan'].sum())
                gd = total_gf - total_ga
                clean_sheets = len(df_past[df_past['Kebobolan'] == 0])

                # Form string
                form_badges = []
                for _, r in df_past.iterrows():
                    if r['res_code'] == 'W':
                        form_badges.append("<span style='background:#dcfce7; color:#166534; padding:2px 7px; border-radius:4px; font-weight:700; font-size:0.8rem; margin-right:4px;'>W</span>")
                    elif r['res_code'] == 'D':
                        form_badges.append("<span style='background:#fef9c3; color:#854d0e; padding:2px 7px; border-radius:4px; font-weight:700; font-size:0.8rem; margin-right:4px;'>D</span>")
                    else:
                        form_badges.append("<span style='background:#fee2e2; color:#991b1b; padding:2px 7px; border-radius:4px; font-weight:700; font-size:0.8rem; margin-right:4px;'>L</span>")
                form_html = "".join(form_badges)

                # Summary Row
                pm1, pm2, pm3, pm4 = st.columns(4)
                with pm1:
                    st.metric("Rekor Pertandingan", f"{wins}M - {draws}S - {losses}K", f"Total {total_played} Laga")
                with pm2:
                    st.markdown(f"""
                        <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; text-align: left;">
                            <div style="font-size: 0.78rem; color: #64748b; font-weight: 600; text-transform: uppercase;">Form Terkini</div>
                            <div style="margin-top: 5px;">{form_html}</div>
                        </div>
                    """, unsafe_allow_html=True)
                with pm3:
                    st.metric("Gol & Selisih (GD)", f"{total_gf} Gol · {total_ga} Kebobolan", f"Selisih Gol: {'+' if gd > 0 else ''}{gd}")
                with pm4:
                    st.metric("Clean Sheet", f"{clean_sheets} CS", f"Rasio CS: {(clean_sheets/total_played*100):.0f}%" if total_played > 0 else "0%")

                # Table Display
                disp_past_cols = [
                    'Gameweek', 'Tanggal', 'Lawan', 'Lokasi', 'Skor Akhir', 'Hasil',
                    'Pencetak Gol', 'Pemberi Asis', 'Bonus BPS'
                ]
                st.dataframe(
                    df_past[disp_past_cols],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(f"Belum ada data pertandingan selesai untuk {selected_club} musim ini.")

            st.markdown("---")

            # 2. UPCOMING FIXTURES TABLE FOR THIS CLUB (MULTI-COMPETITION FOOTBALL-DATA.ORG + FPL FALLBACK)
            st.markdown(f"##### 📅 Jadwal Pertandingan Mendatang: **{selected_club}**")
            
            fb_team_id = get_football_data_team_id(selected_club)
            fb_matches = None
            err_code = None
            
            if fb_team_id:
                fb_matches, err_code = fetch_football_data_upcoming_matches(fb_team_id)

            # Jika data jadwal lintas kompetisi dari football-data.org tersedia
            if fb_matches and isinstance(fb_matches, list) and len(fb_matches) > 0:
                multi_fixtures_list = []
                for m in fb_matches:
                    comp_dict = m.get('competition', {})
                    comp_label = get_competition_label(comp_dict)
                    comp_code = comp_dict.get('code', '')
                    kickoff_wib = format_utc_to_wib(m.get('utcDate'))
                    
                    home_team = m.get('homeTeam', {})
                    away_team = m.get('awayTeam', {})
                    is_home = (home_team.get('id') == fb_team_id)
                    opp_obj = away_team if is_home else home_team
                    opp_name = opp_obj.get('shortName') or opp_obj.get('name', 'Lawan')
                    
                    stage_raw = m.get('stage', '')
                    matchday = m.get('matchday')
                    if matchday:
                        round_str = f"Matchday {matchday}" if comp_code != 'PL' else f"GW {matchday}"
                    elif stage_raw:
                        round_str = stage_raw.replace('_', ' ').title()
                    else:
                        round_str = "-"
                    
                    # Hubungkan FDR jika merupakan pertandingan Premier League
                    fdr_val = None
                    if comp_code == 'PL' or 'Premier League' in comp_dict.get('name', ''):
                        if raw_fixtures and t_id is not None:
                            for fx in raw_fixtures:
                                is_played = bool(fx.get('finished') or fx.get('finished_provisional') or fx.get('started'))
                                if not is_played:
                                    h_id = fx.get('team_h')
                                    a_id = fx.get('team_a')
                                    if (h_id == t_id and is_home) or (a_id == t_id and not is_home):
                                        fdr_val = fx.get('team_h_difficulty') if is_home else fx.get('team_a_difficulty')
                                        break
                    
                    info_diff = f"FDR {fdr_val}" if fdr_val is not None else ("⭐ Kompetisi UEFA" if "Champions" in comp_label or "Europa" in comp_label or "Conference" in comp_label else "🏆 Kompetisi Piala")

                    multi_fixtures_list.append({
                        'Kompetisi': comp_label,
                        'Tanggal Kickoff (WIB)': kickoff_wib,
                        'Lawan': opp_name,
                        'Lokasi': '🏠 Kandang (Home)' if is_home else '✈️ Tandang (Away)',
                        'Babak / Ronde': round_str,
                        'Tingkat Kesulitan / Info': info_diff,
                    })

                df_multi_fix = pd.DataFrame(multi_fixtures_list)
                
                # Filter Kompetisi jika ada ragam kompetisi
                all_comps = ["Semua Kompetisi"] + sorted(list(df_multi_fix['Kompetisi'].unique()))
                
                col_info, col_filter = st.columns([3, 2])
                with col_info:
                    st.caption(f"🌐 *Football-Data.org Aktif: Memuat {len(df_multi_fix)} jadwal mendatang di seluruh kompetisi untuk **{selected_club}**.*")
                with col_filter:
                    if len(all_comps) > 2:
                        sel_comp = st.selectbox("Filter Kompetisi:", options=all_comps, key=f"filter_comp_{selected_club}", label_visibility="collapsed")
                        if sel_comp != "Semua Kompetisi":
                            df_multi_fix = df_multi_fix[df_multi_fix['Kompetisi'] == sel_comp]

                st.dataframe(
                    df_multi_fix.head(10),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                # Keterangan status football-data.org jika tidak memuat multi-kompetisi
                if err_code == "NO_TOKEN":
                    st.caption(
                        "ℹ️ *Menampilkan jadwal resmi Premier League (FPL). Untuk memuat seluruh jadwal kompetisi "
                        "(termasuk UEFA Champions League, FA Cup, Carabao Cup) dari Football-Data.org, "
                        "konfigurasikan API Token `FOOTBALL_DATA_API_KEY` pada Settings / Secrets.*"
                    )
                elif err_code == "403_FORBIDDEN":
                    st.warning("⚠️ *API Token Football-Data.org merespon 403 Forbidden (Periksa validitas X-Auth-Token Anda). Menampilkan jadwal Premier League dari FPL sebagai fallback.*")
                elif err_code == "429_RATE_LIMIT":
                    st.warning("⏳ *Batas request Football-Data.org (10 call/menit) tercapai. Menampilkan jadwal Premier League dari FPL sebagai fallback.*")
                elif err_code:
                    st.caption(f"ℹ️ *Football-Data.org status: {err_code}. Menampilkan jadwal Premier League dari FPL:*")

                club_fixtures_list = []
                if raw_fixtures and t_id is not None:
                    for fx in raw_fixtures:
                        is_played = bool(fx.get('finished') or fx.get('finished_provisional') or fx.get('started'))
                        if not is_played:
                            h_id = fx.get('team_h')
                            a_id = fx.get('team_a')
                            if h_id == t_id or a_id == t_id:
                                is_home = (h_id == t_id)
                                opp_id = a_id if is_home else h_id
                                opp_name = club_t_map.get(opp_id, f"Team {opp_id}")
                                diff = fx.get('team_h_difficulty') if is_home else fx.get('team_a_difficulty')
                                kickoff = fx.get('kickoff_time', '')
                                kickoff_str = kickoff[:10] if kickoff else '-'

                                club_fixtures_list.append({
                                    'Kompetisi': '🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League',
                                    'Gameweek': f"GW {fx.get('event', '-')}",
                                    'Lawan': opp_name,
                                    'Lokasi': '🏠 Kandang (Home)' if is_home else '✈️ Tandang (Away)',
                                    'FDR (Tingkat Kesulitan)': diff if diff is not None else 3,
                                    'Tanggal Kickoff': kickoff_str
                                })

                if club_fixtures_list:
                    df_club_fix = pd.DataFrame(club_fixtures_list).head(6)
                    st.dataframe(
                        df_club_fix,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "FDR (Tingkat Kesulitan)": st.column_config.NumberColumn(
                                "FDR (1-5)",
                                help="Skala 1 (Sangat Mudah) hingga 5 (Sangat Sulit)",
                                format="%d"
                            )
                        }
                    )
                else:
                    st.info(f"Jadwal mendatang untuk {selected_club}: Lawan terdekat adalah {c_info.get('Lawan Berikutnya', '-')}")

        # TAB 5: DISPERSION & SINGLE-PLAYER DEPENDENCY ANALYSIS (ONE-MAN TEAM)
        with v_tab5:
            st.markdown("###### 🎯 Analisis Dispersi Poin & Dependensi Single Player (One-Man Team)")
            st.caption(
                "Analisis ini mengukur variasi dan sebaran poin antar pemain dalam setiap klub Premier League "
                "(khusus pemain aktif dengan **menit bermain > 0**). Metrik ini dirancang untuk mendeteksi apakah performa "
                "FPL suatu tim sangat bertumpu pada **satu pemain kunci (single player reliance)** atau terdistribusi secara **kolektif/merata**."
            )

            dep_top = df_teams.sort_values(by="% Poin Top Player", ascending=False).iloc[0]
            dep_bottom = df_teams.sort_values(by="% Poin Top Player", ascending=True).iloc[0]
            avg_league_sd = float(df_teams['Std Dev Poin Pemain'].mean())
            avg_league_pct = float(df_teams['% Poin Top Player'].mean())

            d1, d2, d3, d4 = st.columns(4)
            with d1:
                st.metric(
                    "🎯 Tim Paling Bergantung",
                    f"{dep_top['Klub']} ({dep_top['% Poin Top Player']}%)",
                    f"Top Asset: {dep_top['Top Aset FPL']} ({dep_top['Status Dependensi']})"
                )
            with d2:
                st.metric(
                    "🤝 Tim Paling Kolektif/Merata",
                    f"{dep_bottom['Klub']} ({dep_bottom['% Poin Top Player']}%)",
                    f"Top: {dep_bottom['Top Aset FPL']} ({dep_bottom['Status Dependensi']})"
                )
            with d3:
                st.metric(
                    "📏 Rata-rata Std Deviasi EPL",
                    f"{avg_league_sd:.2f} pts",
                    "Variasi Poin Skuad Aktif"
                )
            with d4:
                st.metric(
                    "📊 Rata-rata Kontribusi Top Player",
                    f"{avg_league_pct:.1f}%",
                    "Porsi Poin 1 Pemain Terbaik"
                )

            st.markdown("---")

            all_statuses = [
                "⚠️ Ekstrem (One-Man Team)",
                "⚡ Tinggi (Talisman Reliant)",
                "⚖️ Moderat (Semi-Kolektif)",
                "🤝 Kolektif (Merata)"
            ]

            # Chart Controls
            c_disp1, c_disp2 = st.columns([2, 1])
            with c_disp1:
                disp_metric = st.selectbox(
                    "Pilih Metrik Dispersi Utama untuk Ditampilkan:",
                    options=[
                        "% Poin Top Player (Porsi Poin Disumbang Pemain Terbaik)",
                        "Std Dev Poin Pemain (Standar Deviasi Poin Skuad Aktif)",
                        "CV Poin Pemain (Koefisien Variasi / Dispersi Relatif)"
                    ],
                    index=0,
                    key="dispersion_metric_choice"
                )
            with c_disp2:
                disp_filter_status = st.multiselect(
                    "Filter Status Dependensi:",
                    options=all_statuses,
                    default=all_statuses,
                    key="dispersion_status_filter"
                )

            metric_col_map = {
                "% Poin Top Player (Porsi Poin Disumbang Pemain Terbaik)": "% Poin Top Player",
                "Std Dev Poin Pemain (Standar Deviasi Poin Skuad Aktif)": "Std Dev Poin Pemain",
                "CV Poin Pemain (Koefisien Variasi / Dispersi Relatif)": "CV Poin Pemain"
            }
            active_disp_col = metric_col_map[disp_metric]

            df_disp = df_teams.copy()
            if disp_filter_status:
                df_disp = df_disp[df_disp['Status Dependensi'].isin(disp_filter_status)]
            else:
                st.info("ℹ️ Silakan pilih minimal satu status dependensi pada filter di atas.")

            if df_disp.empty:
                st.warning("⚠️ Tidak ada klub yang memenuhi kriteria filter status dependensi.")
            else:
                # 1. Horizontal Bar Chart of Dependency Ranking
                df_disp_sorted = df_disp.sort_values(by=active_disp_col, ascending=True)

                color_discrete_map = {
                    "⚠️ Ekstrem (One-Man Team)": "#ef4444",
                    "⚡ Tinggi (Talisman Reliant)": "#f97316",
                    "⚖️ Moderat (Semi-Kolektif)": "#eab308",
                    "🤝 Kolektif (Merata)": "#22c55e"
                }

                fig_disp_bar = px.bar(
                    df_disp_sorted,
                    x=active_disp_col,
                    y="Klub",
                    orientation='h',
                    color="Status Dependensi",
                    color_discrete_map=color_discrete_map,
                    category_orders={"Status Dependensi": all_statuses},
                    hover_data=["Top Aset FPL", "Rata-rata Poin Pemain", "Std Dev Poin Pemain", "% Poin Top Player", "CV Poin Pemain", "Pemain Aktif"],
                    text="Top Aset FPL",
                    title=f"Peringkat Dependensi Tim Premier League: {disp_metric}"
                )
                fig_disp_bar.update_traces(
                    textposition='auto'
                )
                fig_disp_bar.update_layout(
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#f8fafc",
                    font=dict(family="Plus Jakarta Sans", size=12, color="#1e293b"),
                    height=560,
                    xaxis=dict(gridcolor="#e2e8f0", title=active_disp_col),
                    yaxis=dict(gridcolor="#e2e8f0", title=""),
                    margin=dict(l=20, r=30, t=50, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_disp_bar, use_container_width=True)

                # 2. Quadrant Scatter Plot: Rata-rata Poin vs Std Deviasi / % Poin Top Player
                st.markdown("###### 🔍 Kuadran Sebaran: Efisiensi Rata-rata Tim vs Tingkat Ketergantungan")
                
                avg_x_val = float(df_teams['Rata-rata Poin Pemain'].mean())
                avg_y_val = float(df_teams[active_disp_col].mean())

                fig_quadrant = px.scatter(
                    df_disp,
                    x="Rata-rata Poin Pemain",
                    y=active_disp_col,
                    color="Status Dependensi",
                    color_discrete_map=color_discrete_map,
                    category_orders={"Status Dependensi": all_statuses},
                    size="Total Poin Skuad",
                    hover_name="Klub",
                    hover_data=["Top Aset FPL", "% Poin Top Player", "Std Dev Poin Pemain", "Pemain Aktif", "Indeks Kekuatan"],
                    text="Klub",
                    title=f"Matriks Kuadran: Rata-rata Poin Pemain vs {active_disp_col}"
                )
                fig_quadrant.update_traces(textposition='top center', marker=dict(line=dict(width=1, color="#334155")))
                fig_quadrant.add_vline(x=avg_x_val, line_dash="dash", line_color="#94a3b8", annotation_text="Rata-rata Tim Liga")
                fig_quadrant.add_hline(y=avg_y_val, line_dash="dash", line_color="#94a3b8", annotation_text="Rata-rata Dispersi Liga")
                fig_quadrant.update_layout(
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#f8fafc",
                    font=dict(family="Plus Jakarta Sans", size=12, color="#1e293b"),
                    height=520,
                    xaxis=dict(gridcolor="#e2e8f0", title="Rata-rata Poin per Pemain Aktif (pts)"),
                    yaxis=dict(gridcolor="#e2e8f0", title=active_disp_col),
                    margin=dict(l=20, r=30, t=50, b=20)
                )
                st.plotly_chart(fig_quadrant, use_container_width=True)

                # 3. Detailed Data Table
                st.markdown("###### 📋 Tabel Komprehensif Dispersi & Status Ketergantungan Klub")
                disp_table_cols = [
                    'Klub', 'Status Dependensi', 'Top Aset FPL', '% Poin Top Player', 'Std Dev Poin Pemain', 'CV Poin Pemain',
                    'Rata-rata Poin Pemain', 'Pemain Aktif', 'Total Poin Skuad', 'Top Scorer', 'Top Creator', 'Indeks Kekuatan'
                ]
                st.dataframe(
                    df_disp[disp_table_cols].sort_values(by="% Poin Top Player", ascending=False),
                    use_container_width=True,
                    height=400,
                    column_config={
                        "Klub": st.column_config.TextColumn("Klub", pinned=True, width="medium"),
                        "Status Dependensi": st.column_config.TextColumn("Status Dependensi", width="medium"),
                        "Top Aset FPL": st.column_config.TextColumn("Top Aset FPL", width="medium"),
                        "% Poin Top Player": st.column_config.ProgressColumn(
                            "% Top Asset",
                            min_value=0,
                            max_value=40,
                            format="%.1f%%",
                            width="medium",
                            help="Persentase total poin tim yang diraih oleh 1 pemain terbaik."
                        ),
                        "Indeks Kekuatan": st.column_config.ProgressColumn(
                            "Indeks Kekuatan",
                            min_value=0,
                            max_value=100,
                            format="%.1f",
                            width="medium"
                        ),
                        "Std Dev Poin Pemain": st.column_config.NumberColumn(
                            "Std Dev Poin",
                            format="%.2f",
                            width="small",
                            help="Standar deviasi poin antar pemain aktif (menit > 0)."
                        ),
                        "CV Poin Pemain": st.column_config.NumberColumn(
                            "CV Variasi",
                            format="%.2f",
                            width="small",
                            help="Rasio Standar Deviasi terhadap Rata-rata Poin. Mengukur dispersi relatif tanpa bias rata-rata poin tim."
                        ),
                        "Rata-rata Poin Pemain": st.column_config.NumberColumn("Rata2 Pts", format="%.2f pts", width="small"),
                        "Pemain Aktif": st.column_config.NumberColumn("Aktif", format="%d", width="small"),
                        "Total Poin Skuad": st.column_config.NumberColumn("Total Pts", format="%d pts", width="small"),
                        "Top Scorer": st.column_config.TextColumn("Top Scorer", width="medium"),
                        "Top Creator": st.column_config.TextColumn("Top Creator", width="medium")
                    }
                )

            # 4. Strategic FPL Takeaways
            st.markdown("---")
            st.markdown("##### 💡 Rekomendasi Taktis FPL Berdasarkan Dependensi Tim")
            rec1, rec2 = st.columns(2)
            with rec1:
                st.info(
                    "**⚠️ Tim dengan Dependensi Ekstrem / Tinggi (One-Man Team):**\n"
                    "- **Prioritas Transfer:** Wajib memiliki pemain pilar tim tersebut jika jadwalnya (FDR) bagus (misal: Cole Palmer, Haaland, Mbeumo, Salah).\n"
                    "- **Hindari Aset Pelapis:** Hindari berinvestasi pada penyerang/gelandang kedua dari tim ini karena potensi poin mereka jauh lebih rendah.\n"
                    "- **Risiko Cedera:** Jika pemain pilar absen, hindari seluruh aset penyerangan tim tersebut karena efisiensi tim akan anjlok drastis."
                )
            with rec2:
                st.success(
                    "**🤝 Tim dengan Dependensi Moderat / Kolektif (Balanced Team):**\n"
                    "- **Potensi Aset Diferensial:** Poin terdistribusi merata (misal: Arsenal, Brighton, Man City saat rotasi). Banyak alternatif pemain dengan harga lebih murah.\n"
                    "- **Risiko Rotasi & Pembagian Poin:** Kurang ideal untuk dijadikan kapten permanen karena gol dan bonus points kerap terbagi ke beberapa pemain.\n"
                    "- **Stabilitas Tim:** Tim lebih tahan banting terhadap cedera satu pemain kunci karena sistem tim berjalan secara kolektif."
                )

        # TAB 6: FORM 5 LAGA TERAKHIR (OPPONENT-ADJUSTED)
        with v_tab6:
            st.markdown("##### 🔥 Form Tim 5 Laga Terakhir (Disesuaikan Kekuatan Lawan)")
            st.caption(
                "Mengidentifikasi tim yang sedang **kuat** dan **lemah** dalam 5 laga selesai terakhir: "
                "**40% Serangan** (60% xG + 40% Gol) + **40% Pertahanan** (40% xGC + 35% Kebobolan + 25% Clean Sheet) + "
                "**20% Hasil (PPG)**. Seluruh metrik disesuaikan dengan kekuatan lawan (multiplier `0.70x – 1.35x` relatif rata-rata liga)."
            )

            df_form = calculate_team_recent_form(fpl_data, df_teams, fixtures_data, last_n=5)

            if df_form.empty:
                st.info("Belum ada data pertandingan selesai yang cukup untuk menghitung Form 5 Laga.")
            else:
                top_form = df_form.iloc[0]
                bot_form = df_form.iloc[-1]
                top_att_form = df_form.sort_values(by='Skor Serangan L5M', ascending=False).iloc[0]
                top_def_form = df_form.sort_values(by='Skor Pertahanan L5M', ascending=False).iloc[0]

                fk1, fk2, fk3, fk4 = st.columns(4)
                with fk1:
                    st.metric(
                        "🔥 Terkuat L5M",
                        f"{top_form['Klub']}",
                        f"Skor {top_form['Skor Form L5M']:.1f} · {top_form['Rekor (W-D-L)']}"
                    )
                with fk2:
                    st.metric(
                        "⚔️ Serangan Terpanas L5M",
                        f"{top_att_form['Klub']}",
                        f"Skor {top_att_form['Skor Serangan L5M']:.1f} · {top_att_form['GF']} Gol ({top_att_form['xG']:.1f} xG)"
                    )
                with fk3:
                    st.metric(
                        "🛡️ Pertahanan Terkokoh L5M",
                        f"{top_def_form['Klub']}",
                        f"Skor {top_def_form['Skor Pertahanan L5M']:.1f} · {top_def_form['GA']} GA ({top_def_form['Clean Sheet']} CS)"
                    )
                with fk4:
                    st.metric(
                        "❄️ Terlemah L5M",
                        f"{bot_form['Klub']}",
                        f"Skor {bot_form['Skor Form L5M']:.1f} · {bot_form['Rekor (W-D-L)']}",
                        delta_color="inverse"
                    )

                st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
                ch_col1, ch_col2 = st.columns(2)

                with ch_col1:
                    top5 = df_form.head(5).copy()
                    top5['Kelompok'] = 'Top 5 Terkuat'
                    bot5 = df_form.tail(5).copy()
                    bot5 = bot5[~bot5['team_id'].isin(top5['team_id'])]
                    bot5['Kelompok'] = 'Bottom 5 Terlemah'
                    df_tb = pd.concat([top5, bot5], ignore_index=True).sort_values(by='Skor Form L5M', ascending=True)

                    fig_tb = px.bar(
                        df_tb,
                        x='Skor Form L5M',
                        y='Klub',
                        orientation='h',
                        color='Kelompok',
                        color_discrete_map={'Top 5 Terkuat': '#10b981', 'Bottom 5 Terlemah': '#ef4444'},
                        text='Skor Form L5M',
                        hover_data=['Rekor (W-D-L)', 'Tren Hasil', 'GF - GA', 'xG - xGC', 'Avg Kekuatan Lawan'],
                        title='Top 5 Terkuat vs Bottom 5 Terlemah (Form L5M)'
                    )
                    fig_tb.update_traces(texttemplate='%{text:.1f}', textposition='outside')
                    fig_tb.update_layout(
                        xaxis_range=[0, 108],
                        xaxis_title='Skor Form L5M (0–100)',
                        yaxis_title='',
                        legend_title='',
                        height=380,
                        margin=dict(l=10, r=20, t=42, b=20),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                    )
                    st.plotly_chart(fig_tb, use_container_width=True)

                with ch_col2:
                    df_q = df_form.copy()
                    df_q['Ukuran Titik'] = df_q['Skor Form L5M'].clip(lower=18.0)
                    fig_q = px.scatter(
                        df_q,
                        x='Skor Serangan L5M',
                        y='Skor Pertahanan L5M',
                        text='Kode',
                        color='Status Form',
                        size='Ukuran Titik',
                        size_max=22,
                        color_discrete_map={
                            '🔥 Sedang Kuat': '#10b981',
                            '⚖️ Stabil': '#f59e0b',
                            '❄️ Sedang Lemah': '#ef4444',
                        },
                        hover_name='Klub',
                        hover_data={'Ukuran Titik': False, 'Skor Form L5M': True, 'Rekor (W-D-L)': True, 'Tren Hasil': True, 'GF - GA': True, 'xG - xGC': True, 'Avg Kekuatan Lawan': True},
                        title='Kuadran Serangan vs Pertahanan (5 Laga Terakhir)'
                    )
                    fig_q.add_hline(y=50, line_dash='dash', line_color='#94a3b8', opacity=0.6)
                    fig_q.add_vline(x=50, line_dash='dash', line_color='#94a3b8', opacity=0.6)
                    fig_q.update_traces(textposition='top center', textfont=dict(size=10))
                    fig_q.update_layout(
                        xaxis_range=[-5, 108],
                        yaxis_range=[-5, 108],
                        xaxis_title='Skor Serangan L5M (Adj)',
                        yaxis_title='Skor Pertahanan L5M (Adj)',
                        legend_title='',
                        height=380,
                        margin=dict(l=10, r=20, t=42, b=20),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                    )
                    st.plotly_chart(fig_q, use_container_width=True)

                st.markdown("###### 📋 Tabel Peringkat Form 5 Laga Terakhir")
                form_cols = [
                    'Peringkat', 'Klub', 'Status Form', 'Skor Form L5M', 'Δ vs Musim',
                    'Skor Serangan L5M', 'Skor Pertahanan L5M', 'Skor Hasil L5M',
                    'Rekor (W-D-L)', 'Tren Hasil', 'PPG', 'GF - GA', 'xG - xGC',
                    'Clean Sheet', 'Avg Kekuatan Lawan', 'Daftar Lawan'
                ]
                st.dataframe(
                    df_form[form_cols],
                    use_container_width=True,
                    hide_index=True,
                    height=520,
                    column_config={
                        "Peringkat": st.column_config.NumberColumn("#", width="small"),
                        "Klub": st.column_config.TextColumn("Klub", pinned=True, width="medium"),
                        "Status Form": st.column_config.TextColumn("Status", width="medium"),
                        "Skor Form L5M": st.column_config.ProgressColumn(
                            "Form L5M",
                            min_value=0,
                            max_value=100,
                            format="%.1f",
                            width="medium",
                            help="40% Serangan L5M + 40% Pertahanan L5M + 20% Hasil (PPG), seluruhnya disesuaikan kekuatan lawan."
                        ),
                        "Δ vs Musim": st.column_config.NumberColumn(
                            "Δ vs Musim",
                            format="%+.1f",
                            width="small",
                            help="Selisih Skor Form L5M terhadap rata-rata (Skor Serangan & Pertahanan) musim berjalan."
                        ),
                        "Skor Serangan L5M": st.column_config.ProgressColumn(
                            "Serang L5M",
                            min_value=0,
                            max_value=100,
                            format="%.1f",
                            width="small"
                        ),
                        "Skor Pertahanan L5M": st.column_config.ProgressColumn(
                            "Bertahan L5M",
                            min_value=0,
                            max_value=100,
                            format="%.1f",
                            width="small"
                        ),
                        "Skor Hasil L5M": st.column_config.NumberColumn(
                            "Hasil L5M",
                            format="%.1f",
                            width="small",
                            help="Skor PPG 5 laga terakhir setelah penyesuaian kekuatan lawan (0–100)."
                        ),
                        "Tren Hasil": st.column_config.TextColumn(
                            "Tren (Lama→Baru)",
                            width="small",
                            help="Urutan hasil 5 laga terakhir dari paling lama ke paling baru."
                        ),
                        "PPG": st.column_config.NumberColumn("PPG", format="%.2f", width="small", help="Poin per laga aktual (tanpa penyesuaian lawan)."),
                        "Clean Sheet": st.column_config.NumberColumn("CS", format="%d", width="small"),
                        "Avg Kekuatan Lawan": st.column_config.NumberColumn(
                            "Rata2 Lawan",
                            format="%.1f",
                            width="small",
                            help="Rata-rata Indeks Kekuatan lawan yang dihadapi dalam 5 laga terakhir."
                        ),
                        "Daftar Lawan": st.column_config.TextColumn(
                            "5 Lawan Terakhir",
                            width="large",
                            help="Urutan lawan dari yang paling lama hingga laga terbaru (H = Home, A = Away)."
                        ),
                    }
                )
    else:
        st.warning("Data tim tidak tersedia.")
