import yaml
from pathlib import Path


def load_yaml(filename):
    with open(Path("k8s") / filename, encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_deployment_configuration():
    deployment = load_yaml("deployment.yaml")

    assert deployment["kind"] == "Deployment"

    spec = deployment["spec"]
    assert spec["replicas"] >= 3

    container = spec["template"]["spec"]["containers"][0]

    assert container["image"] == "warroom-api:v1"
    assert container["imagePullPolicy"] == "Never"

    resources = container["resources"]
    assert "memory" in resources["requests"]
    assert "cpu" in resources["requests"]
    assert "memory" in resources["limits"]
    assert "cpu" in resources["limits"]

    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"

    volume_mount = container["volumeMounts"][0]
    assert volume_mount["mountPath"] == "/app/artifacts"
    assert volume_mount["readOnly"] is True


def test_service_configuration():
    deployment = load_yaml("deployment.yaml")
    service = load_yaml("service.yaml")

    assert service["kind"] == "Service"
    assert service["spec"]["type"] == "NodePort"
    assert service["spec"]["ports"][0]["nodePort"] == 30080

    deployment_labels = deployment["spec"]["template"]["metadata"]["labels"]
    service_selector = service["spec"]["selector"]

    assert service_selector == deployment_labels
