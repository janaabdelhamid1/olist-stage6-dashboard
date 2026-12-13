import glob
import os
import pandas as pd
import streamlit as st


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.astype(str).str.contains(r"^Unnamed")].copy()
    first_col = df.columns[0]
    mask = ~df[first_col].astype(str).str.match(r"^(<<<<<<<|=======|>>>>>>>)")
    return df[mask].reset_index(drop=True)


def render_missing_sections(orders_df: pd.DataFrame | None = None):
    st.divider()
    tab_olap, tab_ml_notes, tab_stage7 = st.tabs([
        "OLAP Cube (ROLAP)",
        "ML Target & Leakage Policy",
        "Business Insights & Recommendations (Stage 7)",
    ])

    with tab_olap:
        st.subheader("OLAP Server Architecture: ROLAP")
        st.write(
            "This project uses **ROLAP (Relational OLAP)** over a relational Star Schema "
            "stored in SQLite/SQL (`olist_dw_backupp.sql`). Aggregations run dynamically via "
            "SQL/relational `GROUP BY` queries without maintaining a separate pre-aggregated MOLAP cube. "
            "ROLAP was selected because Olist has ~100k orders, making relational queries fast, "
            "zero-cost on Streamlit Cloud, and straightforward to refresh when new batches arrive."
        )

        if orders_df is not None and len(orders_df) > 0:
            df = clean_df(orders_df)
            date_col = next((c for c in df.columns if "purchase" in c.lower() or "date" in c.lower()), None)
            if date_col:
                dt = pd.to_datetime(df[date_col], errors="coerce")
                df["year"] = dt.dt.year
                df["quarter"] = "Q" + dt.dt.quarter.astype("Int64").astype(str)
                df["month"] = dt.dt.to_period("M").astype(str)

            val_col = next((c for c in ["price", "payment_value", "total_revenue", "revenue"] if c in df.columns), None)
            id_col = "order_id" if "order_id" in df.columns else df.columns[0]
            state_col = next((c for c in ["customer_state", "state"] if c in df.columns), None)
            city_col = next((c for c in ["customer_city", "city"] if c in df.columns), None)

            op = st.radio(
                "OLAP Operation (Roll-up / Drill-down)",
                ["Roll-up: Year", "Drill-down: Year -> Quarter", "Drill-down: Month", "Drill-down: State -> City"],
                horizontal=True,
            )

            agg_dict = {"orders": (id_col, "nunique")}
            if val_col:
                agg_dict["revenue"] = (val_col, "sum")

            if op == "Roll-up: Year" and "year" in df.columns:
                st.dataframe(df.groupby("year", as_index=False).agg(**agg_dict), use_container_width=True)
            elif op == "Drill-down: Year -> Quarter" and {"year", "quarter"}.issubset(df.columns):
                st.dataframe(df.groupby(["year", "quarter"], as_index=False).agg(**agg_dict), use_container_width=True)
            elif op == "Drill-down: Month" and "month" in df.columns:
                st.dataframe(df.groupby("month", as_index=False).agg(**agg_dict), use_container_width=True)
            elif op == "Drill-down: State -> City" and state_col and city_col:
                sel_state = st.selectbox("Select State", sorted(df[state_col].dropna().astype(str).unique()))
                sub = df[df[state_col].astype(str) == sel_state]
                st.dataframe(sub.groupby(city_col, as_index=False).agg(**agg_dict), use_container_width=True)

            if state_col and "year" in df.columns and val_col:
                st.markdown("**Pivot Table (Rows: State | Columns: Year | Values: Revenue)**")
                swap = st.checkbox("Swap Pivot Axes (Rows: Year | Columns: State)")
                idx, col = ("year", state_col) if swap else (state_col, "year")
                piv = pd.pivot_table(df, values=val_col, index=idx, columns=col, aggfunc="sum", fill_value=0.0)
                st.dataframe(piv, use_container_width=True)
        else:
            st.info("Pass your main merged orders DataFrame into `render_missing_sections(df)` to enable live Roll-up, Drill-down, and Pivot tables.")

    with tab_ml_notes:
        st.subheader("Classification Target & Data Leakage Prevention")
        st.markdown(
            """
            - **Target Variable (`is_late`):** Binary indicator equal to `1` when
              `order_delivered_customer_date > order_estimated_delivery_date`, and `0` otherwise.
            - **Prediction Time:** Order checkout / approval (before actual delivery occurs).
            - **Excluded Post-Delivery Features (Leakage Removal):** `delay_days`, `is_late`,
              `order_delivered_customer_date`, and `order_delivered_carrier_date` are strictly
              excluded from the feature matrix `X` because they are unknown at prediction time
              and deterministically reveal the target.
            - **Valid Pre-Delivery Features:** `price`, `freight_value`, `freight_to_price`,
              product weight/dimensions, item count, seller/customer state pair, estimated
              delivery window (`estimated_days`), and purchase calendar features.
            """
        )
        for csv_path in sorted(glob.glob(os.path.join("stage 5", "*.csv"))):
            st.markdown(f"**{os.path.basename(csv_path)}**")
            st.dataframe(clean_df(pd.read_csv(csv_path)), use_container_width=True)

    with tab_stage7:
        st.subheader("Stage 7: Business Insights & Actionable Recommendations")
        st.markdown(
            """
            1. **Prioritize High-Delay Corridors:** Focus carrier SLAs and regional fulfillment
               hubs on states with the highest late-delivery rates to protect review scores.
            2. **Cap Seller Handling Delays:** Introduce automated dispatch reminders and ranking
               penalties for sellers exceeding target handling time before carrier handoff.
            3. **Rebalance Freight-to-Price Ratios:** Bundle low-ticket, heavy items or offer
               threshold-based shipping subsidies where freight dominates order value.
            4. **Act on RFM Customer Segments:** Retain *Champions* and *Loyal* buyers with early
               access perks, and run targeted win-back vouchers for *At-Risk* and *Hibernating* cohorts.
            5. **Deploy Pre-Delivery Late-Order Alerts:** Score incoming orders with the leak-free
               classifier to trigger proactive customer updates and carrier escalation before SLA breach.
            """
        )
