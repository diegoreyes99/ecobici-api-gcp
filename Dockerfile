# Usamos Python 3.9 (muy estable)
FROM python:3.9-slim

# Instalar dependencias del sistema necesarias para XGBoost
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Definir directorio de trabajo
WORKDIR /app

# Copiar todos los archivos de tu carpeta al contenedor
COPY . .

# Instalar las librerías de Python
RUN pip install --no-cache-dir -r requirements.txt

# Exponer el puerto 8080 (Estándar de Google Cloud)
EXPOSE 8080

# Comando para arrancar la API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
