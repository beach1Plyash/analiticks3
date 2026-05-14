from openai import OpenAI
import pandas as pd

client = OpenAI(
    api_key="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",
    base_url="https://openrouter.ai/api/v1"
)

def analyze_with_llm(df: pd.DataFrame, filename: str) -> dict:
    basic_stats = {
        "filename": filename,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "numeric_cols": df.select_dtypes(include='number').columns.tolist(),
        "categorical_cols": df.select_dtypes(include='object').columns.tolist(),
    }

    sample = df.head(10).to_string()
    describe = df.describe().to_string()

    prompt = f"""Ты профессиональный анализатор данных. Проанализируй этот датасет.

Название файла: {filename}
Размер: {basic_stats['rows']} строк, {basic_stats['columns']} столбцов

Первые 10 строк:
{sample}

Основная статистика:
{describe}

Выполни полный анализ на РУССКОМ языке:
1. Ключевые выводы и инсайты
2. Проблемы в данных (Какие есть пропуски, выбросы, дисбаланс и т д)
3. Рекомендации по дальнейшему анализу
4. Возможные бизнес-выводы, если применимо

Форматируй ответ красиво с использованием markdown, но без смайликов и лишних символов."""

    response = client.chat.completions.create(
        model="qwen/qwen3.6-plus",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=2500
    )

    return {
        "basic_stats": basic_stats,
        "insights": response.choices[0].message.content,
        "df": df
    }