# Image de base officielle AWS pour les fonctions Lambda en conteneur.
# Contient déjà le Runtime Interface Client (RIC), pas besoin d'uvicorn.
FROM public.ecr.aws/lambda/python:3.11

# Copie et installation des dépendances directement dans le répertoire
# de la tâche Lambda (LAMBDA_TASK_ROOT)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --target "${LAMBDA_TASK_ROOT}"

COPY src/ ${LAMBDA_TASK_ROOT}/src/
COPY models/ ${LAMBDA_TASK_ROOT}/models/

# Le handler pointe vers l'objet "handler" (Mangum) dans src/app.py
CMD ["src.app.handler"]
