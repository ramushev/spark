// Spark dev pipeline for the server Jenkins runs on: clone, build the Docker image, test, deploy it on this server's
// Docker with the NVIDIA GPU, and clean up old images. If the new container does not come up, the previous image is
// started again.
//
// Setup: a Pipeline job with this file as its script. Plugins: Pipeline, Git, Docker Pipeline. The Jenkins agent needs
// the docker CLI (with this server's Docker socket) and curl; the server needs the NVIDIA driver and container runtime.
// Spark runs with --no-auth: keep PORT closed to the internet.
//
// Models live in the spark-models volume: download one in Settings -> Models, or
//   docker cp ./model.gguf spark-dev:/models/
// Calibrate once per model, with spark-dev stopped:
//   docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -v spark-models:/models -v spark-cache:/cache \
//     spark:dev calibrate --model /models/<file>.gguf

pipeline {
  agent any

  parameters {
    string(name: 'BRANCH', defaultValue: 'dev', description: 'Branch to deploy.')
    string(name: 'MODEL', defaultValue: '',
           description: 'GGUF file in the models volume to load at start, e.g. model.gguf. Empty: choose one in the web UI.')
  }

  options {
    skipDefaultCheckout()                  // the Clone stage does it
    disableConcurrentBuilds()
    buildDiscarder(logRotator(numToKeepStr: '20'))
    timeout(time: 2, unit: 'HOURS')
  }

  environment {
    REPO_URL  = 'https://github.com/ramushev/spark.git'
    IMAGE     = 'spark'                    // spark:new is the image being tested, spark:dev the one that runs
    CONTAINER = 'spark-dev'
    HOST_ADDR = '192.168.0.115'            // this server's address: spark is published on it
    PORT      = '9090'
    // This server's NVIDIA runtime is in CDI mode and refuses --gpus; with a plain NVIDIA Container Toolkit,
    // '--gpus all' works too.
    GPU       = '--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all'
  }

  stages {
    stage('Clone') {
      steps {
        deleteDir()
        git branch: params.BRANCH, url: env.REPO_URL
        script {
          env.COMMIT = sh(script: 'git rev-parse --short=7 HEAD', returnStdout: true).trim()
          currentBuild.displayName = "#${env.BUILD_NUMBER} ${params.BRANCH} ${env.COMMIT}"
        }
      }
    }

    stage('Build') {
      steps {
        sh 'docker build --pull --label org.opencontainers.image.revision="$(git rev-parse HEAD)" -t "$IMAGE:new" .'
      }
    }

    stage('Test') {
      steps {
        script {
          // GPU and model tests skip themselves without a GPU or weights. Downloads are kept outside the workspace;
          // each run builds from a fresh clone, so incremental data and debug info would only fill the disk.
          docker.image('rust:1-bookworm').inside {
            withEnv(["CARGO_HOME=${env.WORKSPACE}@tmp/cargo-home", 'CARGO_INCREMENTAL=0', 'CARGO_PROFILE_TEST_DEBUG=0']) {
              sh 'rustup component add rustfmt && cargo fmt --check && cargo test --locked'
            }
          }
          docker.image('node:22-bookworm-slim').inside {
            sh 'node --test tools/testing/test_web_dashboard.cjs'
          }
        }
        sh 'docker run --rm "$IMAGE:new" --help >/dev/null'     // the image starts
      }
    }

    stage('Deploy') {
      steps {
        // On SIGTERM the server refuses new requests and finishes the accepted ones.
        sh 'docker stop -t 300 "$CONTAINER" || true; docker rm -f "$CONTAINER" || true'
        script { env.DEPLOYING = 'true' }
        runSpark("${env.IMAGE}:new")
        waitHealthy()
        sh 'docker tag "$IMAGE:new" "$IMAGE:dev"'
        script { env.DEPLOYING = 'false' }      // the new container is healthy: nothing to roll back
      }
    }

    stage('Cleanup') {
      steps {
        // The image spark:dev pointed to before this deploy, and build cache unused for a day. A failed run leaves
        // them for the next successful one.
        sh 'docker image prune -f || true; docker builder prune -af --filter until=24h || true'
      }
    }
  }

  post {
    success {
      echo "Spark ${params.BRANCH} ${env.COMMIT} runs at http://${env.HOST_ADDR}:${env.PORT}"
    }
    unsuccessful {
      script {
        // Only when Deploy took the old container down and the new one did not come up: show why, and start the
        // previous image again.
        if (env.DEPLOYING == 'true') {
          sh 'docker logs --tail 80 "$CONTAINER" || true; docker rm -f "$CONTAINER" || true'
          if (sh(script: 'docker image inspect "$IMAGE:dev" >/dev/null 2>&1', returnStatus: true) == 0) {
            echo 'Starting the previous image again'
            runSpark("${env.IMAGE}:dev")
          }
        }
      }
    }
    cleanup {
      deleteDir()                          // the next run clones again
    }
  }
}

// Runs the server from image `ref`. Inside the container spark binds 0.0.0.0, so the address people open it at must be
// an allowed Host. The volumes keep the models and the cache (calibration, compiled kernels, expert placement).
void runSpark(String ref) {
  withEnv(["REF=${ref}"]) {
    sh '''
      docker run -d --name "$CONTAINER" --restart unless-stopped $GPU -p "$HOST_ADDR:$PORT:8080" \
        -v spark-models:/models -v spark-cache:/cache "$REF" \
        serve --no-auth --gpu --addr 0.0.0.0:8080 --allowed-hosts "$HOST_ADDR" --models-dir /models \
        ${MODEL:+--model "/models/$MODEL"}
    '''
  }
}

// Waits for GET /health to answer 200 (the model is loaded), or 503 "no model" when no MODEL was given. Fails when the
// container stops or restarts, or after 10 minutes (a large model takes a while to load).
void waitHealthy() {
  timeout(time: 10, unit: 'MINUTES') {
    waitUntil {
      def state = sh(script: 'docker inspect -f "{{.State.Running}} {{.RestartCount}}" "$CONTAINER"', returnStdout: true).trim()
      if (state != 'true 0') {
        error "the new container stopped or restarted (${state})"
      }
      def health = sh(script: 'curl -s -w " %{http_code}" "http://$HOST_ADDR:$PORT/health" || true', returnStdout: true).trim()
      return health.endsWith(' 200') || (!params.MODEL && health.contains('"no model"'))
    }
  }
}
