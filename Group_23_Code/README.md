# RecSys Assignment 4

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running Models and Combinations

### Running Combinations

Our submission was based on `main_run.py` where we run ensemble models that combine multiple recommendation models together.

It can be run as follows:
```python
python main_run.py
```

We find BPR and SasRec to give the best score on the leaderboard, so we use them in combination.

### Running Individual Models

We also tried different model which can be seen in `run_model.py` to train and evaluate individual recommendation models. The available models are:

```python
python run_model.py --model {model_name}
```

```python
MODELS = {
    "popularity": run_popularity,
    "itemknn": run_itemknn,
    "content": run_content,
    "bpr": run_bpr,
    "lightgcn": run_lightgcn,
    "sasrec": run_sasrec,
}
```




