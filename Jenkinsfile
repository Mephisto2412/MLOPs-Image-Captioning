pipeline {
  agent any
  environment {
    REGISTRY = "ghcr.io/yourorg"
    IMAGE = "${REGISTRY}/image-captioning:latest"
  }
  stages {
    stage('Checkout') { steps { checkout scm } }
    stage('Tests') { steps { sh 'pytest -q || true' } }
    stage('Train-Smoke') {
      steps {
        // Run a short smoke training (1 epoch small dataset) to validate pipeline
        sh 'python scripts/train.py --dataset_dir data/ --epochs 1'
      }
    }
    stage('Build') {
      steps {
        sh 'docker build -t $IMAGE docker/'
      }
    }
    stage('Push') {
      steps {
        withCredentials([usernamePassword(credentialsId: 'docker-creds', usernameVariable: 'USER', passwordVariable: 'PASS')]) {
          sh 'echo $PASS | docker login ghcr.io -u $USER --password-stdin'
          sh 'docker push $IMAGE'
        }
      }
    }
    stage('Deploy') {
      steps {
        echo 'Deploy step: run docker-compose on target host or use kubectl'
        // sh "ssh deploy@host 'cd /opt/app && docker-compose pull && docker-compose up -d'"
      }
    }
  }
}
