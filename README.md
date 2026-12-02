# 🎨 Neural Style Transfer using AdaIN

A deep learning-based **Neural Style Transfer (NST)** application that combines the content of one image with the artistic style of another image using **Adaptive Instance Normalization (AdaIN)**.

The project allows users to upload a content image and a style image and generate a new image that preserves the original content while applying the artistic appearance of the selected style.

## 🚀 Project Overview

Neural Style Transfer is a computer vision technique that uses deep learning to apply the artistic style of one image to another.

This project uses **Adaptive Instance Normalization (AdaIN)** to transfer style features from a style image to a content image.

### ✨ Key Features

- 📸 Upload a content image.
- 🎨 Upload a style reference image.
- 🧠 Generate stylized images using the AdaIN model.
- ⚡ Efficient style transfer using a trained neural network.
- 🌐 User-friendly web interface built with Flask.
- 🖼️ View and save generated stylized images.

## 🧠 How It Works

The project follows these main steps:

1. **Content Image:** Extracts the structural and semantic information from the input image.
2. **Style Image:** Extracts artistic features such as textures, colors, and patterns.
3. **VGG Encoder:** Extracts feature representations from both images.
4. **AdaIN:** Aligns the mean and standard deviation of content features with style features.
5. **Decoder:** Reconstructs the stylized image from the transferred features.
6. **Output:** Generates an image combining the content and artistic style.

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- Flask
- NumPy
- Pillow (PIL)
- HTML
- CSS
- VGG-19
- Adaptive Instance Normalization (AdaIN)

## 📂 Project Structure

```text
NST_PROJECT/
│
├── NST_Code/
│   ├── app.py
│   ├── train.py
│   ├── vgg_normalised.pth
│   ├── decoder_final.pth
│   │
│   ├── utils/
│   │   ├── models.py
│   │   └── utils.py
│   │
│   ├── templates/
│   │   └── index.html
│   │
│   ├── static/
│   │   └── uploads/
│   │
│   ├── content_data/
│   ├── style_data/
│   └── experiment/
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd NST_PROJECT
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Application

```bash
cd NST_Code
python app.py
```

### 7. Open in Browser

```text
http://127.0.0.1:5000
```

## 📊 Model Architecture

The project uses three main components:

- **Encoder:** Pre-trained VGG-19 network for extracting image features.
- **AdaIN Module:** Transfers the statistical characteristics of the style image to the content features.
- **Decoder:** Reconstructs the final stylized image.

## 🎯 Project Objective

The main objective is to develop an AI-powered image stylization application that can transfer artistic styles between images using deep learning and computer vision techniques.

## 🔮 Future Improvements

- Add more artistic style options.
- Improve image processing speed.
- Deploy the application online.
- Support high-resolution image generation.
- Add adjustable style strength.

## 👨‍💻 Author

**Harikesh Prajapati**

B.Tech in Electronics and Communication Engineering

Interested in Artificial Intelligence, Machine Learning, Deep Learning, and Generative AI.

---

⭐ If you find this project interesting, consider giving the repository a star!
