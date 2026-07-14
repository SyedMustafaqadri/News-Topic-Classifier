Here is the updated project specification modified specifically for your deployment phase, using your saved model folder (`ag_news_model`) and focusing entirely on building the Streamlit UI for custom text testing.

---

# Project Specification: Streamlit UI for Fine-Tuned BERT Classifier

## 1. System Architecture & Tech Stack

* **Core Frameworks:** `transformers`, `torch`
* **Deployment UI:** `streamlit`
* **Model Pipeline:** Local Model Loader (`./ag_news_model`) → Inference Pipeline → UI Output

---

## 2. Execution Pipeline & Agent Tasks

### Phase 1: Model & Tokenizer Loading (`src/inference.py`)

* **Path Configuration:** Point the loading mechanism to your saved directory: `./ag_news_model`.
* **Initialization:**
* Load the fine-tuned model using `AutoModelForSequenceClassification.from_pretrained("./ag_news_model")`.
* Load the associated tokenizer using `AutoTokenizer.from_pretrained("./ag_news_model")`.


* **Label Mapping:** Create a hardcoded dictionary to map model outputs (0, 1, 2, 3) to AG News text labels:
* `0`: World
* `1`: Sports
* `2`: Business
* `3`: Sci/Tech



### Phase 2: Inference Function (`src/inference.py`)

* Create a clean `predict_headline(text)` function:
* Accept a raw string input copied from external news sources.
* Tokenize the input text (`truncation=True`, `padding=True`, `return_tensors="pt"`).
* Pass tensors through the model using `torch.no_grad()` to save memory.
* Apply Softmax to the output logits to calculate individual confidence percentages.
* Return both the predicted text category and the confidence score.



### Phase 3: Streamlit Interface Design (`app.py`)

* **Layout:** Clean, lightweight single-page layout.
* **Input Area:** A large text area component (`st.text_area`) allowing you to paste custom news headlines or entire short articles easily.
* **Trigger Action:** A "Run Prediction" button.
* **Visual Output Display:**
* Display the winning category clearly using a large header or stylized success box.
* Show a progress bar or metric component representing the confidence percentage (e.g., "Confidence: 94.5%").



---

## 3. Expected Directory Structure

```text
news_classifier_ui/
├── ag_news_model/            # Your local folder containing config.json, pytorch_model.bin, etc.
├── notebook/                 # Notebook for training the model
│   └── fine_tuning.ipynb     # Jupyter notebook for fine-tuning the model
├── src/
│   ├── __init__.py
│   └── inference.py          # Script handling local loading and mathematical predictions
├── app.py                    # Main Streamlit user interface entry point
└── requirements.txt          # App dependencies: streamlit, transformers, torch

```
