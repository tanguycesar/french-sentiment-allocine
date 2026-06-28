.PHONY: setup data train test predict clean

setup:
	pip install -r requirements.txt

data:
	python -m src.data

train:
	python -m src.train --sample 40000

test:
	pytest -q

predict:
	python -m src.predict "Un chef-d'oeuvre, j'ai adore." "Nul et ennuyeux, a eviter."

clean:
	rm -rf artifacts/*.joblib results/metrics.json __pycache__ .pytest_cache
