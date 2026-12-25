# Putting the project online

The browser demo is already live on GitHub Pages (Settings → Pages → Deploy from branch `main`, folder `/docs`).
The sections below are optional: they put the Python/Streamlit version on Hugging Face Spaces as well.

## 1. GitHub
1. On github.com click **New repository**. Name it `complaint-triage`, keep it **Public**, do not add a README (the project has one).
2. Unzip the project folder on your computer. In a terminal inside that folder:
   ```bash
   git init
   git add .
   git commit -m "Complaint triage: end-to-end ML service"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/complaint-triage.git
   git push -u origin main
   ```
   (No terminal? On the new repository page choose **uploading an existing file** and drag the folder contents in. Files
   over 25 MB cannot be uploaded this way; the largest, `models/text_cnn.pt`, is about 10 MB, so it is fine.)
3. Open the **Actions** tab. The CI workflow runs the tests and builds the Docker image. If it fails, open the failed step and
   send me the error text.

## 2. Hugging Face Space (the live demo link)
1. Create a free account at huggingface.co, then **New → Space**. Name `complaint-triage`, choose **Docker** as the SDK
   (Blank template), hardware **CPU basic (free)**, visibility Public.
2. Add the project files to the Space repository (same two options as above: `git push` or the web upload).
   The Space needs: `Dockerfile`, `requirements.txt`, `src/`, `app/`, `models/`, `reports/`, `tests/fixtures/`.
3. **Important:** the Space's `README.md` must start with the settings block from `deploy_hf_space_README.md`
   (`sdk: docker`, `app_port: 7860`). Copy that file's contents into the Space's `README.md`.
4. The Space builds for a few minutes. When the status says **Running**, the page is your live demo link.

## 3. Finish
- Paste the Space URL into the `Live demo` line at the top of `README.md` and push again.
- Add the GitHub and Space links to your resume only after the Space shows Running and you have opened it yourself.

## Optional: fill in the two blank rows of the results table
Open `notebooks/colab_distilbert_finetune.ipynb` in Colab (GPU runtime), set `REPO_URL`, run all cells, then add the resulting
`reports/metrics_distilbert.json` to the repository. Same for `colab_llm_zeroshot.ipynb` (needs an API key). The app's
comparison table and the README should then be updated with the numbers you obtained.
