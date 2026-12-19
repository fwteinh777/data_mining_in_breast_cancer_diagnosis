import tkinter as tk
from tkinter import ttk,messagebox
def calculate():
    try:
        values=[int(entry.get()) for entry in entries]
        if any(value<1 or value>10 for value in values):
            raise ValueError
    except ValueError:
        messagebox.showerror("Error","Enter integers from 1 to 10")
        return
    model=algorithm.get()
    if model=="SVM":
     from svm_gia_nea import predict_risk
    elif model=="Random Forest":
     from random_forest_gia_nea import predict_risk
    elif model=="Logistic Regression":
     from logistic_regression_gia_nea import predict_risk
    risk=predict_risk(values)
    if risk<0.33:
        level="Low Risk"
        color="green"
    elif risk<0.67:
        level="Moderate Risk"
        color="orange"
    else:
        level="High Risk"
        color="red"
    result_window=tk.Toplevel(window)
    window.withdraw()
    result_window.title("Assessment Results")
    result_window.geometry("500x550")
    result_window.configure(background="#937649")
    tk.Label(result_window,text="Cytological Characteristics",
             font=("Arial",16,"bold"),fg="#392607",bg="#E8B684").pack(pady=15)
    for feature,value in zip(given,values):
        tk.Label(result_window,text=f"{feature}: {value}",
                 font=("Arial",11),fg="#392607",bg="#E8B684").pack(pady=3)
    tk.Label(result_window,text=f"Algorithm: {model}",
             font=("Arial",12),fg="#392607",bg="#E8B684").pack(pady=15)
    tk.Label(result_window,text="Estimated Probability of Malignancy",
             font=("Arial",12),fg="#392607",bg="#E8B684").pack()
    tk.Label(result_window,text=f"{risk*100:.2f}%",
             font=("Arial",28,"bold"),fg=color).pack(pady=5)
    tk.Label(result_window,text=level,
             font=("Arial",18,"bold"),fg=color).pack(pady=5)
    tk.Label(result_window,text="Experimental assessment - Not a diagnosis",
             font=("Arial",9)).pack(pady=10)
window=tk.Tk()
window.title("Breast Cancer Risk Assessment")
window.geometry("500x600")
window.configure(background="#937649")
given=['Clump Thickness',
    'Uniformity of Cell Size',
    'Uniformity of Cell Shape',
    'Marginal Adhesion',
    'Single Epithelial Cell Size',
    'Bare Nuclei',
    'Bland Chromatin',
    'Normal Nucleoli',
    'Mitoses']
entries=[]
tk.Label(window,text="Cytological Characteristics",
         font=("Arial",16,"bold"),fg="#392607",bg="#E8B684").grid(
         row=0,column=0,columnspan=2,pady=15)
for i,feature in enumerate(given):
    tk.Label(window,text=feature,fg="#392607",bg="#E8B684").grid(
        row=i+1,column=0,padx=15,pady=10)
    entry=tk.Entry(window)
    entry.grid(row=i+1,column=1)
    entries.append(entry)
tk.Label(window,text="Select Algorithm",fg="#392607",bg="#E8B684").grid(
    row=10,column=0,pady=15)
algorithm=ttk.Combobox(
    window,
    values=["SVM","Random Forest","Logistic Regression"],
    state="readonly")
algorithm.grid(row=10,column=1)
algorithm.current(0)
button=tk.Button(window,text="Calculate Risk",command=calculate,fg="#392607",bg="#E8B684")
button.grid(row=11,column=0,columnspan=2,pady=20)
window.mainloop()