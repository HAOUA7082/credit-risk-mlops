# Credit Risk API — MLOps

API de prédiction du risque de défaut de crédit, basée sur le dataset
`credit_risk_dataset.csv`. Pipeline sklearn (Forêt Aléatoire, ROC-AUC ≈ 0.92)
servi via FastAPI, conteneurisé avec Docker, déployé sur AWS avec CI/CD
GitHub Actions.

## Structure du projet

```
credit_risk_mlops/
├── data/
│   └── credit_risk_dataset.csv
├── src/
│   ├── train.py        # Entraîne et sauvegarde le pipeline (models/model.joblib)
│   ├── app.py           # API FastAPI (/health, /predict)
│   └── schemas.py       # Validation Pydantic des entrées/sorties
├── models/
│   └── model.joblib      # Généré par train.py (non versionné si volumineux)
├── tests/
│   └── test_api.py
├── .github/workflows/
│   └── ci-cd.yml         # Tests -> build Docker -> push ECR -> déploiement App Runner
├── Dockerfile
├── requirements.txt
└── requirements-dev.txt
```

## Utilisation en local

```bash
pip install -r requirements-dev.txt
python src/train.py          # entraîne et sauvegarde models/model.joblib
uvicorn src.app:app --reload # lance l'API sur http://localhost:8000
pytest tests/ -v             # lance les tests
```

Documentation interactive : http://localhost:8000/docs

## Avec Docker

```bash
docker build -t credit-risk-api .
docker run -p 8000:8000 credit-risk-api
```

## Déploiement AWS (Lambda conteneurisée + ECR — scale-to-zero)

Contrairement à App Runner (qui facture une instance minimale même au
repos), une fonction Lambda ne coûte **rien tant qu'elle n'est pas
appelée** — facturation à la requête et à la durée d'exécution. En
contrepartie, le premier appel après une période d'inactivité (cold
start) est plus lent le temps de charger le modèle (~1-3s selon la
mémoire allouée).

### 1. Créer le repository ECR

```bash
aws ecr create-repository --repository-name credit-risk-api --region eu-west-3
```

### 2. Build et push manuel (premier déploiement)

```bash
aws ecr get-login-password --region eu-west-3 | \
  docker login --username AWS --password-stdin <account_id>.dkr.ecr.eu-west-3.amazonaws.com

docker build -t credit-risk-api .
docker tag credit-risk-api:latest <account_id>.dkr.ecr.eu-west-3.amazonaws.com/credit-risk-api:latest
docker push <account_id>.dkr.ecr.eu-west-3.amazonaws.com/credit-risk-api:latest
```

### 3. Créer un rôle d'exécution pour Lambda

```bash
aws iam create-role --role-name credit-risk-lambda-role \
  --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"Service": "lambda.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }]
  }'

aws iam attach-role-policy --role-name credit-risk-lambda-role \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
```

### 4. Créer la fonction Lambda à partir de l'image ECR

```bash
aws lambda create-function \
  --function-name credit-risk-api \
  --package-type Image \
  --code ImageUri=<account_id>.dkr.ecr.eu-west-3.amazonaws.com/credit-risk-api:latest \
  --role arn:aws:iam::<account_id>:role/credit-risk-lambda-role \
  --memory-size 1024 \
  --timeout 15 \
  --region eu-west-3
```

`--memory-size 1024` : le modèle joblib (scaler + one-hot + forêt
aléatoire) est chargé en mémoire à chaque cold start ; 1024 Mo est un bon
point de départ, ajustable ensuite selon les logs CloudWatch.

### 5. Exposer l'API publiquement (Function URL)

Le plus simple pour démarrer, sans passer par API Gateway :

```bash
aws lambda create-function-url-config \
  --function-name credit-risk-api \
  --auth-type NONE

aws lambda add-permission \
  --function-name credit-risk-api \
  --action lambda:InvokeFunctionUrl \
  --statement-id FunctionURLAllowPublicAccess \
  --principal "*" \
  --function-url-auth-type NONE
```

L'URL générée (visible via `aws lambda get-function-url-config
--function-name credit-risk-api`) sert directement les routes `/health`
et `/predict`. Pour une API plus "pro" (clés API, throttling, domaine
personnalisé), tu pourras migrer vers API Gateway plus tard — la fonction
Lambda ne change pas.

### 6. Configurer le CI/CD (GitHub Actions)

Dans les secrets du repo GitHub (`Settings > Secrets and variables > Actions`),
ajouter uniquement :

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`

(L'utilisateur IAM associé a aussi besoin de la permission
`lambda:UpdateFunctionCode`, en plus d'ECR — ajoute la policy managée
`AWSLambda_FullAccess`, ou une policy plus restrictive en prod.)

Chaque push sur `main` déclenchera : tests → entraînement → build Docker →
push vers ECR → `aws lambda update-function-code` avec la nouvelle image.

## Endpoints

| Méthode | Route      | Description                              |
|---------|-----------|-------------------------------------------|
| GET     | `/health`  | Vérifie que l'API et le modèle sont prêts |
| POST    | `/predict` | Retourne la prédiction de défaut          |

### Exemple de requête

```json
POST /predict
{
  "person_age": 27,
  "person_income": 55000,
  "person_home_ownership": "RENT",
  "person_emp_length": 4.0,
  "loan_intent": "EDUCATION",
  "loan_grade": "B",
  "loan_amnt": 8000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.15,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 5
}
```

### Réponse

```json
{
  "loan_status": 0,
  "default_probability": 0.08,
  "risk_level": "faible"
}
```

## Notes

- Le modèle actuel est une Forêt Aléatoire (100 arbres). XGBoost a été testé
  dans le notebook d'origine et peut être une alternative à comparer.
- Le préprocesseur (scaling + one-hot encoding) est inclus dans le même
  `Pipeline` que le modèle et sauvegardé en un seul fichier `.joblib`, ce qui
  élimine tout risque de décalage entre entraînement et service.
