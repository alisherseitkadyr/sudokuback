Render deployment steps

1) Commit your repo (include `digit_resnet_model.h5` if it's small enough). If the model is large, store it in object storage and download during build.

2) Create `requirements.txt` (already present) listing dependencies. We recommend `tensorflow-cpu` for CPU-only servers.

3) Add a start command. We include a `Procfile` with:

   web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1

4) Push your repository to GitHub/GitLab.

5) On Render.com:
   - Create a new "Web Service".
   - Connect your GitHub repo and select the branch.
   - Environment: Python 3 (default). Render will run `pip install -r requirements.txt` during build.
   - Start Command: use the Procfile or set:
       gunicorn app:app --bind 0.0.0.0:$PORT --workers 1
   - Set any environment variables (e.g., `PORT` if you want a custom port).

6) Model file handling:
   - If `digit_resnet_model.h5` is committed to the repo it will be available at runtime in the project root. This is simplest for small models (~<50MB).
   - For larger models, add a build step to download the model from object storage (S3/GCS) in the Build Command. Example Build Command:

       pip install -r requirements.txt && python -c "import urllib.request; urllib.request.urlretrieve('https://my-bucket.s3.amazonaws.com/digit_resnet_model.h5','digit_resnet_model.h5')"

7) After deployment, test endpoints:
   - GET /health
   - POST /recognize (multipart/form-data file)

Notes
- The app uses `TF_CPP_MIN_LOG_LEVEL=2` to reduce TensorFlow warnings.
- We use `tensorflow-cpu` to avoid GPU dependency on Render. If you want GPU, choose a provider with GPU instances and install the appropriate TF + CUDA drivers.
