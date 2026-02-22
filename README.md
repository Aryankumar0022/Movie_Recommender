
# 🎬 Movie Recommender System

A Netflix-style Movie Recommendation System built using **Python**, **Machine Learning**, and the **MovieLens Small Dataset**.

This project demonstrates how collaborative filtering works using matrix factorization (Truncated SVD) and evaluates model performance using RMSE.

---

## 📌 Features

* ✅ Load and preprocess MovieLens dataset
* ✅ User–Movie rating matrix creation
* ✅ Sparse matrix optimization
* ✅ Matrix factorization using Truncated SVD
* ✅ Movie recommendation generation
* ✅ Model evaluation using RMSE
* ✅ Beginner-friendly modular code

---

## 📊 Dataset Used

**MovieLens Latest Small Dataset**

* 100,000 ratings
* 9,000 movies
* 600 users
* Size: ~1MB

Source:
[https://grouplens.org/datasets/movielens/](https://grouplens.org/datasets/movielens/)

---

## ⚙️ Tech Stack

* Python 3.x
* Pandas
* NumPy
* Scikit-learn
* SciPy


---

## 🚀 Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Movie_Recommender.git
cd Movie_Recommender
```

---

### 2️⃣ Create virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Linux / Mac
```

Windows:

```
venv\Scripts\activate
```

---

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

If no requirements file:

```bash
pip install pandas numpy scikit-learn scipy
```

---

### 4️⃣ Run the project

```bash
python recommender.py
```

---

## 🧠 How It Works

1. Load ratings dataset
2. Create User-Movie interaction matrix
3. Convert to sparse matrix
4. Apply Truncated SVD (Matrix Factorization)
5. Reconstruct predicted ratings
6. Recommend top movies for a given user

---

## 📈 Model Evaluation

We evaluate the recommender using:

* Root Mean Squared Error (RMSE)

Lower RMSE → Better prediction accuracy.

---

## 🔮 Future Improvements

* Add content-based filtering
* Hybrid recommender system
* Deploy as web app
* Add authentication system
* Improve UI with React + Tailwind
* Deploy to cloud (AWS / Render)

---

## 🖥 Example Output

```
Top 10 Recommended Movies for User 10:
1. The Dark Knight
2. Inception
3. Interstellar
...
```

---


---
