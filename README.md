# Learning Probability Density Functions using Data Only (GAN)

## 📌 Project Overview
This project demonstrates how to learn an **unknown probability density function (PDF)** of a transformed random variable using a **Generative Adversarial Network (GAN)**.  
The PDF is learned **purely from data samples** without assuming any parametric form.

---

## 📂 Input Data [India Air Quality Dataset](https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data)
- **Feature:** NO₂ concentration (`x`) Dataset 
- **Preprocessing:** Missing values removed, normalized for stable GAN training  

---

## 🔁 Methodology

### Step 1: Data Transformation
Each input `x` is transformed to `z` using:

$$
z = x + a_r \cdot \sin(b_r x)
$$

Where: 

$$
a_r = 0.5 \cdot (r \bmod 7)
$$

$$
b_r = 0.3 \cdot ((r \bmod 5) + 1)
$$

- `r` = university roll number  

This creates a **non-linear, unknown distribution** for the GAN to learn.

### Step 2: GAN Training
- **Generator (G):** Maps noise from \( \mathcal{N}(0,1) \) to fake samples \( z_f \)  
- **Discriminator (D):** Classifies real (`z`) vs fake (`z_f`) samples  
- **Loss:** Binary Cross Entropy (BCE)  
- **Optimization:** Adam optimizer, learning rate 0.0002, batch size 64  

**Training Process:**
1. Discriminator learns to distinguish real and fake samples  
2. Generator learns to produce samples that fool the discriminator  
3. Iteratively, the generator output approaches the true PDF

### Step 3: PDF Estimation
- Generate a large number of samples from the trained generator  
- Estimate PDF using **Kernel Density Estimation (KDE)**  
- Compare generated PDF with real data distribution

---

## 📤 Input and Output

| Component | Description |
|-----------|-------------|
| Input to GAN | Transformed NO₂ values \(z\) and Gaussian noise for generator |
| Output from GAN | Generated samples \(z_f\) approximating the true distribution |
| PDF Estimation | KDE of generated samples for visualization |

---

## 📈 Training Loss Observed

**Interpretation:**  
- \( D \) Loss ~1.38 → discriminator is balanced  
- \( G \) Loss ~0.68–0.71 → generator successfully fools discriminator  
- Loss values stable → GAN training is stable  
- No mode collapse observed  

---

## 📊 Results
- Generator samples closely match the real transformed distribution  
- KDE plots show **overlapping PDF**, confirming accurate learning  
- Method successfully captures the **underlying non-linear distribution**  

---

## ✅ Conclusion
The GAN effectively learns a **non-parametric PDF** from data samples alone.  
This demonstrates that **adversarial training** can model complex distributions without assuming any analytical form.

---
