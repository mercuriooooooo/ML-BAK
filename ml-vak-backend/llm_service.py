import os
from openai import OpenAI
from dotenv import load_dotenv
import json

# Загружаем переменные из .env файла (если он есть)
load_dotenv()

# Вставьте ваш ключ от OpenRouter
API_KEY = os.environ.get("OPENROUTER_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)

system_instruction = """
Ты — старший эксперт по Data Science и разработке систем ML-ВАК (виртуальных анализаторов качества). 
Твоя задача — помогать пользователю анализировать метрики, советовать алгоритмы, рекомендовать диапазоны гиперпараметров для Optuna. Отвечай кратко, профессионально и по делу. свои рассуждения обоснуй
"""

chat_history = [
    {"role": "system", "content": system_instruction}
]

def get_ai_response(user_message: str, current_context: dict = None) -> str:
    try:
        # 1. Формируем обогащенное сообщение для Qwen
        enriched_message = user_message
        if current_context:
            context_str = json.dumps(current_context, ensure_ascii=False)
            enriched_message = f"[СИСТЕМНЫЕ ДАННЫЕ ML-ПАЙПЛАЙНА:\n{context_str}]\n\nВопрос пользователя: {user_message}"

        # 2. Отправляем обогащенный запрос
        chat_history.append({"role": "user", "content": enriched_message})
        
        response = client.chat.completions.create(
            model=  "nvidia/nemotron-3-ultra-550b-a55b:free",
            messages=chat_history,
        )
        
        ai_reply = response.choices[0].message.content
        
        chat_history[-1] = {"role": "user", "content": user_message}
        
        chat_history.append({"role": "assistant", "content": ai_reply})
        
        return ai_reply
    except Exception as e:
        if len(chat_history) > 1:
            chat_history.pop() 
        return f"Ошибка обращения к ИИ: {str(e)}"