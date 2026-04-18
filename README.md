# Streamlit App on AWS ECS with S3 Model Integration
This project demonstrates deploying a machine learning web app built with **Streamlit** on **AWS ECS (Fargate)**. The app loads a pre-trained model from **Amazon S3**, runs inference, and serves predictions through Streamlit UI.

- Dockerized Streamlit web application registerd on ECR
- Deployed via AWS ECS with Application Load Balancer
- Model loaded securely from Amazon S3

## How to run scripts locally 
```
# Run a unit test
pytest tests/test_model.py

# Run the application on streamlit
# (won't be able to reproduce because the model are fetched from my S3 bucket)
aws configure 
streamlit run cloud_app.py
```

## Deployment to ECS from Docker
```
# Containerize app files locally 
docker buildx build --platform linux/amd64 -t cloudapp .

# Authenticate AWS account
docker login -u AWS -p <ecr login password> <repo URI>

# Tag image
docker tag cloudapp:latest <repo URI>

# Push to ECR
docker push <repo URI>

# Deploy at ECS using AWS website
# 1. create clusters
# 2. add task definitions
# 3. create services with the task definition
# 4. set up networking, EC2 security groups, and load balancing 
```

## App Link  
Link hosted on Streamlit: https://cloudispretty.streamlit.app (might be down due to inactivity)

Link hosted on ECS-ALB: The deployed app link through AWS is no longer available because of charges, but it is shown in the video demo:)


