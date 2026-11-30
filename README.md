# MLOps Lab 5 – Multi-Container ML Pipeline with Docker

Lab Assignment 5 for MLOps (IE-7374), Northeastern University.
Based on Labs/Docker_Labs/Lab2 from the course repo: https://github.com/raminmohammadi/MLOps

## What this project does

This project predicts which of three grape cultivars a wine comes from, using 13 chemical measurements such as alcohol, flavanoids and proline. It runs as three Docker containers. The first trains and compares three models and saves the best one to a shared volume. The second starts only if training succeeded and the model passed a quality check, and serves the model through a dashboard and a JSON API. The third waits until the app is healthy and tests it over the network.

## Customizations I Made

Compared to the original Iris lab:

1. **Dataset:** Replaced the Iris dataset with the wine dataset built into scikit-learn (178 wines, 13 measurements, 3 cultivars). Before training, the data is checked for missing, infinite, negative or non-numeric values, wrong labels, too few rows in a class, and duplicate rows, and training stops with a clear error if anything is wrong.
2. **Model:** Replaced the TensorFlow neural network with three scikit-learn models (logistic regression, SVM and random forest), compared with 5-fold cross-validation on the training data only. The best one is retrained and tested once on the held-out test set. Dropping TensorFlow also makes the images much smaller and faster to build.
3. **Fixed the scaling bug:** In the original lab, the training script scaled the data but never saved the scaler, so the app gave the model unscaled numbers. I put the scaler inside a pipeline that is saved together with the model, so the app can never forget to scale the input.
4. **Quality gate:** If the test accuracy is below `MIN_TEST_ACCURACY` (default 0.90), the training container exits with an error and saves nothing. Because the serving container waits for training to complete successfully, a weak model is never served.
5. **Dashboard:** Replaced the simple form with a dashboard that shows the predicted cultivar, the probability for each cultivar, warnings for unusual values, and a model card with the chosen model, test accuracy, the model comparison and the confusion matrix. A "Load a test wine" button fills the form with a real test wine and shows whether the prediction was correct.
6. **Input checks:** The API rejects missing or unknown fields, text, true/false, empty values, NaN, infinity, negative values and unrealistic values with status 400 and a list of every problem. Values outside the training range are still predicted but come with a warning. Broken JSON, the wrong content type, wrong methods, unknown routes and very large requests also get clear JSON errors instead of crashing.
7. **Fixed the port mismatch:** The original app ran on port 4000 while the Dockerfile and compose file used port 80, so the page could not open. Everything now uses one `PORT` setting (8080).
8. **Docker improvements:** The compose file now builds from the Dockerfile instead of installing libraries every time a container starts. The Dockerfile has five targets (trainer, serving, tester, a build stage and a standalone image), all library versions are pinned, the containers run as a normal user instead of root, the serving container has a health check, the model volume is mounted read-only in the serving container, the app runs with gunicorn instead of Flask's development server, and a `.dockerignore` keeps unneeded files out of the build.
9. **Settings without code changes:** The test size, random seed, number of folds and minimum accuracy can be changed with environment variables in `docker compose`, and bad values are rejected with a clear error.
10. **Testing:** Added 58 unit tests for the data checks, input checks, training, settings and API, plus a live smoke test that sends 15 good and bad requests to the running app. The `api-tests` container runs both automatically.
11.  Screenshots are in `assets/`: the dashboard with a test wine and the model card (`dashboard_prediction.png`), the test results (`test_results.png`), the running containers (`containers.png`) and the quality gate blocking a weak model (`quality_gate.png`).

## How To Run

1. Install Docker Desktop and make sure it is running.
2. In the project folder, run `docker compose up --build`. The trainer prints the model comparison and exits, the serving container starts, and the `api-tests` container prints the test results.
3. Open http://localhost:8080 in a browser to use the dashboard. If port 8080 is already in use, run `HOST_PORT=8081 docker compose up --build` instead and open http://localhost:8081.
4. To see the quality gate block a weak model, stop everything with `Ctrl + C`, then run `MIN_TEST_ACCURACY=0.99 docker compose up`. The trainer exits with an error and the serving container never starts.
5. To stop and clean up, run `docker compose down -v`.
6. To run it as a single image instead, run `docker build -t wine-lab5 .` and then `docker run -p 8080:8080 wine-lab5`. In this image, the model is trained during the build.

## What I Learned

I learned that Docker is not only a way to package code, but also a way to control the order and the rules of a pipeline. With `depends_on` and `service_completed_successfully`, the serving container only starts if training succeeded, so a quality check inside the training script can stop a bad model from ever being served. I also learned that small details decide whether a container really works, such as the port the app listens on matching the port Docker exposes, and that anything a model needs at prediction time, like the scaler, has to be saved together with the model.
