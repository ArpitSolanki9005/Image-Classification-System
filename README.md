# 📷 AI Image Classification System

An AI-powered image classification application built using **Python, TensorFlow, MobileNetV2, and Streamlit**.

The application allows users to capture an image using their browser camera and predicts which category the image belongs to.

## 🚀 Project Overview

This project uses a deep learning model based on MobileNetV2 to classify images into 8 different categories.

### Supported Categories

- ✈️ Airplane
- 🚗 Car
- 🐱 Cat
- 🐶 Dog
- 🌸 Flower
- 🍎 Fruit
- 🏍️ Motorbike
- 👤 Person

## 🛠️ Technologies Used

- Python
- TensorFlow
- MobileNetV2
- OpenCV
- NumPy
- Matplotlib
- Streamlit
- Pillow

## 🧠 Model Information

- Model Architecture: MobileNetV2
- Image Size: 160 × 160 pixels
- Number of Classes: 8
- Training Epochs: 8
- Training Accuracy: 99.86%
- Validation Accuracy: 99.92%

*Note: These are the reported results on the project's training and validation split. Performance on independent real-world images may differ.*

## 📂 Project Structure

```text
Image-Classification-System/
│
├── app.py
├── trainmodel.py
├── image_model.keras
├── class_names.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ArpitSolanki9005/Image-Classification-System.git
```

### 2. Open the project directory

```bash
cd Image-Classification-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Linux / Codespaces:

```bash
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install tensorflow numpy streamlit pillow opencv-python-headless matplotlib
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the provided local or forwarded URL in your browser.

1. Allow camera permission.
2. Capture an image.
3. Wait for the AI model to process it.
4. View the predicted category and confidence score.

## 🏋️ Train the Model

The training script is `trainmodel.py`.

To train the model again, first place the dataset in this directory:

```text
data/natural_images/
```

The dataset should contain one folder per image category.

Then run:

```bash
python trainmodel.py
```

The trained model will be saved as `image_model.keras`.

**Note:** The dataset is not included in this repository. You need to provide it separately before training.

## 🔮 Future Improvements

- Improve prediction accuracy on unseen images.
- Add more image categories.
- Deploy the application online.
- Add prediction history.
- Improve the user interface.

## 👨‍💻 Developer

**Arpit Solanki**

B.Tech – Computer Science and Engineering

GitHub: [@ArpitSolanki9005](https://github.com/ArpitSolanki9005)

---

⭐ If you find this project useful, consider giving it a star!