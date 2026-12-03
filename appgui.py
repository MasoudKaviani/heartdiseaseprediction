import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib
import os
import sys

# --- 1. بارگذاری مدل (با مسیریابی هوشمند) ---
if getattr(sys, 'frozen', False):
    # اگر برنامه به صورت exe اجرا شده باشد
    application_path = os.path.dirname(sys.executable)
else:
    # اگر برنامه به صورت اسکریپت پایتون اجرا شده باشد
    application_path = os.path.dirname(os.path.abspath(__file__))

MODEL_FILENAME = os.path.join(application_path, 'heart_disease_logistic_model.joblib')

if not os.path.exists(MODEL_FILENAME):
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("خطای مدل", f"فایل مدل پیدا نشد!\nمسیر جستجو: {MODEL_FILENAME}\n\nلطفا مطمئن شوید فایل مدل در کنار فایل exe قرار دارد.")
    exit()

model = joblib.load(MODEL_FILENAME)


# --- 2. تابع پیش‌بینی ---
def predict_heart_disease():
    try:
        # گرفتن مقادیر از رابط کاربری و تبدیل به نوع داده مناسب
        # مقادیر عددی به int و float تبدیل می‌شوند
        input_data = {
            'age': int(entry_age.get()),
            'sex': int(combo_sex.get()),
            'cp': int(combo_cp.get()),
            'trestbps': int(entry_trestbps.get()),
            'chol': int(entry_chol.get()),
            'fbs': int(combo_fbs.get()),
            'restecg': int(combo_restecg.get()),
            'thalach': int(entry_thalach.get()),
            'exang': int(combo_exang.get()),
            'oldpeak': float(entry_oldpeak.get()),
            'slope': int(combo_slope.get()),
            'ca': int(combo_ca.get()),
            'thal': int(combo_thal.get())
        }
        
        # تبدیل دیکشنری به دیتافریم (چون مدل با دیتافریم آموزش دیده است)
        # ترتیب ستون‌ها دقیقا مانند زمان آموزش مدل است
        df_input = pd.DataFrame([input_data])
        
        # پیش‌بینی کلاس (0 یا 1)
        prediction = model.predict(df_input)[0]
        
        # گرفتن احتمال (برای نمایش درصد)
        probability = model.predict_proba(df_input)[0]
        prob_disease = probability[1] * 100 # احتمال کلاس 1
        
        # نمایش نتیجه
        if prediction == 1:
            result_text = f"⚠️ هشدار: احتمال وجود بیماری قلبی بالا است.\n(احتمال: {prob_disease:.2f}%)"
            lbl_result.config(text=result_text, fg="red")
        else:
            result_text = f"✅ خبر خوب: احتمال بیماری قلبی پایین است.\n(احتمال بیماری: {prob_disease:.2f}%)"
            lbl_result.config(text=result_text, fg="green")

    except ValueError:
        messagebox.showerror("خطای ورودی", "لطفا برای تمامی فیلدهای عددی، مقادیر معتبر وارد کنید.\n(برای اعشار از نقطه استفاده کنید، مثلا 1.5)")
    except Exception as e:
        messagebox.showerror("خطا", f"یک خطای غیرمنتظره رخ داد:\n{e}")


# --- 3. طراحی رابط کاربری (GUI) ---
root = tk.Tk()
root.title("سیستم پیش‌بینی بیماری قلبی")
root.geometry("500x700")
root.configure(padx=20, pady=20)

# فونت‌ها
font_label = ("Tahoma", 10)
font_entry = ("Tahoma", 10)

# --- کادر اصلی برای فرم ---
frame_form = ttk.LabelFrame(root, text="اطلاعات بیمار را وارد کنید", padding=(15, 15))
frame_form.pack(fill="both", expand=True)

# --- ساخت فیلدها به صورت حلقه (برای کوتاه شدن کد) ---
# فرمت: (نام متغیر در کد، متن لیبل، نوع (Entry یا Combo)، مقادیر Combo)
fields = [
    ("age", "سن (Age):", "Entry", None),
    ("sex", "جنسیت (Sex - 0:زن, 1:مرد):", "Combo", ["0", "1"]),
    ("cp", "نوع درد قفسه سینه (cp - 0تا3):", "Combo", ["0", "1", "2", "3"]),
    ("trestbps", "فشار خون در حالت استراحت (trestbps):", "Entry", None),
    ("chol", "کلسترول (chol):", "Entry", None),
    ("fbs", "قند خون ناشتا > 120 (fbs - 0:خیر, 1:بله):", "Combo", ["0", "1"]),
    ("restecg", "نتیجه نوار قلب (restecg - 0تا2):", "Combo", ["0", "1", "2"]),
    ("thalach", "حداکثر ضربان قلب (thalach):", "Entry", None),
    ("exang", "آنژین ناشی از ورزش (exang - 0:خیر, 1:بله):", "Combo", ["0", "1"]),
    ("oldpeak", "افت ST (oldpeak - اعشاری):", "Entry", None),
    ("slope", "شیب ST (slope - 0تا2):", "Combo", ["0", "1", "2"]),
    ("ca", "تعداد رگ‌های رنگی (ca - 0تا4):", "Combo", ["0", "1", "2", "3", "4"]),
    ("thal", "تالاسمی (thal - 0تا3):", "Combo", ["0", "1", "2", "3"])
]

# دیکشنری برای نگه داشتن ویجت‌ها
widgets = {}

for i, (var_name, label_text, widget_type, options) in enumerate(fields):
    # ساخت لیبل
    lbl = ttk.Label(frame_form, text=label_text, font=font_label)
    lbl.grid(row=i, column=0, sticky="w", pady=5)
    
    # ساخت Entry یا Combobox
    if widget_type == "Entry":
        widget = ttk.Entry(frame_form, font=font_entry, width=15)
        widget.grid(row=i, column=1, sticky="e", pady=5)
    else:
        widget = ttk.Combobox(frame_form, values=options, font=font_entry, width=13, state="readonly")
        widget.current(0) # انتخاب مقدار اول به صورت پیش‌فرض
        widget.grid(row=i, column=1, sticky="e", pady=5)
        
    widgets[var_name] = widget

# اختصاص دادن ویجت‌ها به متغیرهای سراسری برای استفاده در تابع پیش‌بینی
entry_age = widgets['age']
combo_sex = widgets['sex']
combo_cp = widgets['cp']
entry_trestbps = widgets['trestbps']
entry_chol = widgets['chol']
combo_fbs = widgets['fbs']
combo_restecg = widgets['restecg']
entry_thalach = widgets['thalach']
combo_exang = widgets['exang']
entry_oldpeak = widgets['oldpeak']
combo_slope = widgets['slope']
combo_ca = widgets['ca']
combo_thal = widgets['thal']

# --- دکمه پیش‌بینی ---
btn_predict = tk.Button(root, text="پیش‌بینی وضعیت بیمار", font=("Tahoma", 12, "bold"), 
                        bg="#4CAF50", fg="white", command=predict_heart_disease)
btn_predict.pack(pady=20, ipadx=20, ipady=5)

# --- لیبل نمایش نتیجه ---
lbl_result = tk.Label(root, text="نتیجه در اینجا نمایش داده می‌شود", font=("Tahoma", 12, "bold"), pady=10)
lbl_result.pack()

# اجرای برنامه
root.mainloop()