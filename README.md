# Prueba del asistente virtual

Aplicación de prueba del asistente virtual del Observatorio Económico y Social de Nariño. Muestra una burbuja flotante en la esquina inferior derecha que abre un chat. El asistente responde preguntas con base en los documentos de la carpeta `conocimiento`, usando búsqueda híbrida (BM25 y embeddings con RRF) y el modelo Gemini 3.5 Flash Lite.

## Archivos

- `app.py` aplicación de Streamlit
- `requirements.txt` librerías necesarias
- `conocimiento/` documentos en formato markdown que el asistente puede consultar

## Configuración

La clave de la API de Gemini se guarda en los Secrets de Streamlit Community Cloud con el nombre `GEMINI_API_KEY`. Nunca se sube al repositorio.

Autores. Francisco Javier Lagos Tello, Cristian Camilo Linares Guerrero y Julieth Nathaly Viteri Zambrano.
