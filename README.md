# Detección de Fake News con BERT y NLP

**Integrantes:** Luis Alfonso Agudelo Ramírez · Dorian Alejandro Guisao · Julián Lara Aristizábal

Sistema de clasificación binaria (Real / Fake) basado en fine-tuning de DistilBERT sobre el dataset LIAR2, con un agente de verificación que consulta Wikipedia como fuente externa.

---

## Estructura del repositorio

```
├── fake_news_bert_liar2.ipynb           # Entrenamiento y evaluación del modelo
├── agente_verificacion_fakenews.ipynb   # Agente con Wikipedia + Mistral
├── checkpoints/
│   └── distilbert_fakenews/             # Checkpoints guardados por el Trainer
├── tokenized_liar2/                     # Caché local del dataset tokenizado
└── README.md
```

---

## Entorno de desarrollo

El proyecto fue desarrollado y ejecutado en **Lightning Studio** con Python 3.12, usando una GPU T4 (16GB VRAM). Se recomienda un entorno similar para reproducir los resultados sin modificaciones.

También se requiere [Ollama](https://ollama.com) instalado para correr el agente con Mistral localmente:

```bash
# Instalar Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Descargar modelo Mistral (~4GB)
ollama pull mistral
```

---

## Requisitos Python

```bash
pip install transformers[torch] accelerate>=1.1.0 datasets evaluate \
            scikit-learn matplotlib seaborn wordcloud \
            wikipedia-api ollama
```

---

## Uso

### 1. Entrenamiento del modelo

Abrir y ejecutar **`fake_news_bert_liar2.ipynb`** en orden. El notebook:

1. Descarga el dataset `chengxuphd/liar2` desde HuggingFace (o lo lee desde `./tokenized_liar2/` si ya existe el caché).
2. Binariza las etiquetas (Fake / Real) y elimina casos ambiguos (`half-true`).
3. Tokeniza con DistilBERT (`distilbert-base-uncased`, max 128 tokens).
4. Fine-tuning durante 3 épocas y guarda el checkpoint en `./checkpoints/distilbert_fakenews/`.
5. Evalúa con Accuracy, Precision, Recall, F1-score y matriz de confusión.
6. Compara contra baselines: TF-IDF + Logística / Naive Bayes / Árbol / Random Forest.

### 2. Agente de verificación

Requiere que el checkpoint del paso anterior exista. Luego iniciar Ollama:

```bash
ollama serve &
```

Abrir y ejecutar **`agente_verificacion_fakenews.ipynb`**. El agente sigue este flujo:

```
Afirmación
    → DistilBERT  (P(Fake) basado en texto)
    → Mistral     (extrae keyword principal)
    → Wikipedia   (busca evidencia externa)
    → Mistral     (analiza si la evidencia contradice la afirmación)
    → Score combinado → Veredicto final: Real / Fake
```

---

## Checkpoints

Los checkpoints quedan en `./checkpoints/distilbert_fakenews/`. El agente los carga automáticamente. Si no se encuentran, carga el modelo base desde HuggingFace como fallback.

---

## Dataset

[LIAR2](https://huggingface.co/datasets/chengxuphd/liar2) — ~23.000 afirmaciones políticas de PolitiFact con 6 niveles de veracidad, binarizados a **Fake / Real**.

---

## Uso de IA en el desarrollo

Durante el desarrollo del proyecto se utilizó **Claude (Anthropic)** como herramienta de apoyo en varias etapas:

- **Debugging**: identificación de errores en el pipeline de tokenización, carga de checkpoints y configuración de Ollama.
- **Documentación**: redacción de docstrings, comentarios en el código y este mismo README.
- **Revisión de código**: validación de la lógica del agente y del flujo de combinación de scores.
- **Preparación del informe**: estructuración del anteproyecto y del guion para la presentación en video.

El uso de IA fue complementario al trabajo del equipo; todas las decisiones de diseño, arquitectura del modelo y análisis de resultados fueron realizadas por los integrantes.
