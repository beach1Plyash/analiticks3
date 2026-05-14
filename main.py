import streamlit as st
import pandas as pd
import plotly.express as px
from agent import analyze_with_llm

st.set_page_config(page_title="Аналитика данных", layout="wide")
st.title("Аналитика данных на основе LLM модели Qwen")
st.markdown("**Загрузите файл и получите автоматический анализ вашего документа**")

uploaded_file = st.file_uploader("Выберите CSV или Excel файл", type=['csv', 'xlsx', 'xls'])

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.success(f"Файл загружен: **{uploaded_file.name}**")
        
        with st.spinner("LLM анализирует данные"):
            result = analyze_with_llm(df, uploaded_file.name)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Строк", result['basic_stats']['rows'])
        with col2:
            st.metric("Столбцов", result['basic_stats']['columns'])
        with col3:
            st.metric("Пропущенных", result['basic_stats']['missing_values'])
        with col4:
            st.metric("Числовых колонок", len(result['basic_stats']['numeric_cols']))

        st.subheader("Более глубокий анализ LLM")
        st.markdown(result['insights'])
        st.subheader("Визуализация")
        
        numeric_cols = result['basic_stats']['numeric_cols']
        
        if numeric_cols:
            col_left, col_right = st.columns(2)
            
            with col_left:
                if len(numeric_cols) > 1:
                    st.plotly_chart(px.imshow(df[numeric_cols].corr(), text_auto=True, aspect="auto", title="Корреляция числовых признаков"), use_container_width=True)
            
            with col_right:
                col_to_plot = st.selectbox("Выберите колонку для распределения", numeric_cols)
                fig = px.histogram(df, x=col_to_plot, title=f"Распределение: {col_to_plot}")
                st.plotly_chart(fig, use_container_width=True)

            if len(numeric_cols) >= 2:
                x_col = st.selectbox("X-axis", numeric_cols, index=0)
                y_col = st.selectbox("Y-axis", numeric_cols, index=1 if len(numeric_cols)>1 else 0)
                fig_scatter = px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
                st.plotly_chart(fig_scatter, use_container_width=True)

        with st.expander("Исходные данные"):
            st.dataframe(df, use_container_width=True)

    except Exception as e:
        st.error(f"Ошибка при обработке файла: {str(e)}")