import gradio as gr
import pandas as pd
import joblib
import os

# --- 1. بارگذاری مدل ---
MODEL_FILENAME = 'heart_disease_logistic_model.joblib'

if not os.path.exists(MODEL_FILENAME):
    raise FileNotFoundError(f"فایل مدل '{MODEL_FILENAME}' پیدا نشد! لطفا آن را در کنار این اسکریپت قرار دهید.")

model = joblib.load(MODEL_FILENAME)

# --- 2. تابع پیش‌بینی ---
def predict_heart_disease(age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal):
    try:
        # ساخت دیکشنری از ورودی‌ها (حالا مقادیر به درستی به صورت عددی دریافت می‌شوند)
        input_data = {
            'age': int(age),
            'sex': int(sex),
            'cp': int(cp),
            'trestbps': int(trestbps),
            'chol': int(chol),
            'fbs': int(fbs),
            'restecg': int(restecg),
            'thalach': int(thalach),
            'exang': int(exang),
            'oldpeak': float(oldpeak),
            'slope': int(slope),
            'ca': int(ca),
            'thal': int(thal)
        }
        
        # تبدیل به دیتافریم
        df_input = pd.DataFrame([input_data])
        
        # پیش‌بینی
        prediction = model.predict(df_input)[0]
        probability = model.predict_proba(df_input)[0]
        prob_disease = probability[1]
        prob_healthy = probability[0]
        
        # خروجی گرادیو برای Label باید به صورت دیکشنری باشد
        if prediction == 1:
            result_label = {"بیمار (احتمال بالا) ⚠️": prob_disease, "سالم ✅": prob_healthy}
            result_text = f"### ⚠️ هشدار: مدل تشخیص داده است که این بیمار احتمالاً به بیماری قلبی مبتلا است.\n**درصد اطمینان مدل:** {prob_disease * 100:.2f}%"
        else:
            result_label = {"سالم ✅": prob_healthy, "بیمار (احتمال بالا) ⚠️": prob_disease}
            result_text = f"### ✅ خبر خوب: مدل تشخیص داده است که این بیمار سالم است.\n**درصد اطمینان مدل:** {prob_healthy * 100:.2f}%"
            
        return result_label, result_text

    except Exception as e:
        return {"خطا": 1.0}, f"### خطا در پردازش ورودی‌ها:\n{e}"


# --- 3. طراحی رابط کاربری Gradio ---
with gr.Blocks(title="تشخیص بیماری قلبی", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown(
        """
        # 🫀 سیستم هوشمند پیش‌بینی بیماری قلبی
        با استفاده از الگوریتم **لاجستیک ریگرسیون** (دقت مدل حدود ۸۵ درصد)
        لطفا اطلاعات بالینی بیمار را وارد کنید و سپس دکمه پیش‌بینی را بزنید.
        """
    )
    
    with gr.Row():
        # ستون اول: اطلاعات دموگرافیک و پایه
        with gr.Column():
            gr.Markdown("### 👤 اطلاعات پایه")
            age = gr.Number(label="سن (Age)", value=50, precision=0)
            # اصلاح شد: (متن نمایشی، مقدار عددی)
            sex = gr.Radio(choices=[("زن", 0), ("مرد", 1)], label="جنسیت (Sex)", value=1)
            cp = gr.Dropdown(choices=[("نوع 0", 0), ("نوع 1", 1), ("نوع 2", 2), ("نوع 3", 3)], label="نوع درد قفسه سینه (cp)", value=0)
            trestbps = gr.Number(label="فشار خون در حالت استراحت (trestbps)", value=120, precision=0)
            chol = gr.Number(label="کلسترول خون (chol)", value=200, precision=0)
            fbs = gr.Radio(choices=[("خیر (زیر 120)", 0), ("بله (بالای 120)", 1)], label="قند خون ناشتا (fbs)", value=0)
            restecg = gr.Dropdown(choices=[("نرمال", 0), ("ناهنجاری ST-T", 1), ("هایپرتروفی بطن چپ", 2)], label="نتیجه نوار قلب (restecg)", value=1)

        # ستون دوم: نتایج تست‌های ورزشی و بالینی
        with gr.Column():
            gr.Markdown("### 🏥 نتایج تست‌های بالینی")
            thalach = gr.Number(label="حداکثر ضربان قلب (thalach)", value=150, precision=0)
            exang = gr.Radio(choices=[("خیر", 0), ("بله", 1)], label="آنژین ناشی از ورزش (exang)", value=0)
            oldpeak = gr.Number(label="افت ST (oldpeak) - عدد اعشاری", value=1.0, precision=2)
            slope = gr.Dropdown(choices=[("نوع 0", 0), ("نوع 1", 1), ("نوع 2", 2)], label="شیب قطعه ST (slope)", value=2)
            ca = gr.Dropdown(choices=[("0", 0), ("1", 1), ("2", 2), ("3", 3), ("4", 4)], label="تعداد رگ‌های اصلی رنگ‌آمیزی شده (ca)", value=0)
            thal = gr.Dropdown(choices=[("نرمال", 1), ("نقص ثابت", 2), ("نقص قابل برگشت", 3)], label="نوع تالاسمی (thal)", value=2)

    with gr.Row():
        btn_predict = gr.Button("🔍 پیش‌بینی وضعیت بیمار", variant="primary", size="lg")
        
    with gr.Row():
        with gr.Column():
            out_label = gr.Label(label="نتیجه پیش‌بینی")
        with gr.Column():
            out_text = gr.Markdown()

    # اتصال دکمه به تابع
    btn_predict.click(
        fn=predict_heart_disease,
        inputs=[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal],
        outputs=[out_label, out_text]
    )

    gr.Markdown("---\n*توجه: این سیستم صرفاً یک ابزار کمکی مبتنی بر یادگیری ماشین است و جایگزین نظر پزشک متخصص نیست.*")

# --- 4. اجرای برنامه ---
if __name__ == "__main__":
    demo.launch(share=True)