from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# Инициализация моделей
sentiment_analyser = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

try:
    tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
    model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
except Exception as e:
    print(f"Ошибка загрузки модели: {e}")
    tokenizer = None
    model = None

app = Flask(__name__)

def generate_recommendation(mood):
    """Генерация рекомендации сериала по настроению"""
    if model is None or tokenizer is None:
        return "Модель не загружена. Проверьте подключение к интернету."
    
    try:
        prompt = f"Посоветуй один сериал, у которого настроение {mood}. Посоветуй один сериал и кратко объясни почему"
        
        # Исправлены параметры генерации
        inputs = tokenizer(prompt, return_tensors="pt")
        
        # Исправлено: max_length вместо max_leught, top_p вместо imp_p
        output = model.generate(
            **inputs,
            max_length=150,  # Исправлено опечатку
            do_sample=True,
            top_p=0.9,       # Исправлено опечатку
            temperature=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

        text = tokenizer.decode(output[0], skip_special_tokens=True)
        return text[len(prompt):].strip()
    
    except Exception as e:
        return f"Ошибка генерации: {str(e)}"

@app.route('/', methods=['GET', 'POST'])
def index():
    # Инициализация переменных
    recommendation = ""
    user_text = ""
    ai_result = ""
    
    if request.method == "POST":
        user_text = request.form.get("message", "")
        
        if user_text.strip():
            try:
                result = sentiment_analyser(user_text)[0]
                label = result["label"]
                score = result["score"]
                
                print(f"Анализ настроения: {label}, уверенность: {score}")
                
                if label == "positive":
                    mood = "позитивное"
                    recommendation = "У тебя отличное настроение! 🎉"
                elif label == "negative":
                    mood = "грустное"
                    recommendation = "Ты немного грустишь 😢"
                else:
                    mood = "нейтральное"
                    recommendation = "Нейтральное настроение 😐"
                
                # Генерируем рекомендацию
                ai_text = generate_recommendation(mood)
                ai_result = f"Настроение: {recommendation}\nРекомендация: {ai_text}"
                
            except Exception as e:
                ai_result = f"Ошибка анализа настроения: {str(e)}"
        else:
            ai_result = "Пожалуйста, введите текст для анализа настроения"

    return render_template(
        'index.html',
        recommendation=recommendation,
        user_text=user_text,
        ai_result=ai_result
    )

if __name__ == '__main__':
    app.run(debug=True)
    