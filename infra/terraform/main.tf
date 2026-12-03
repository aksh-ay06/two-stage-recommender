locals {
  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}/${var.service_name}:${var.image_tag}"
}

resource "google_project_service" "apis" {
  for_each           = toset(["run.googleapis.com", "artifactregistry.googleapis.com"])
  service            = each.key
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "images" {
  repository_id = "recsys"
  location      = var.region
  format        = "DOCKER"
  description   = "Two-stage recommender images"

  # Keep the 5 most recent images so storage cost stays flat.
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }
  depends_on = [google_project_service.apis]
}

# The service needs no GCP permissions: model and features ship inside the image.
resource "google_service_account" "runtime" {
  account_id   = "${var.service_name}-runtime"
  display_name = "Recommender Cloud Run runtime"
}

resource "google_cloud_run_v2_service" "api" {
  name                = var.service_name
  location            = var.region
  deletion_protection = false
  ingress             = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.runtime.email
    # Load test (results/load_test.md): 2 workers saturate at ~4 in-flight requests (p99 37 ms);
    # beyond that requests only queue, so let Cloud Run add instances instead.
    max_instance_request_concurrency = 4

    scaling {
      min_instance_count = 0 # scale to zero when idle
      max_instance_count = var.max_instances
    }

    containers {
      image = local.image
      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }
      env {
        name  = "WORKERS"
        value = "2"
      }
      # Startup waits for /readyz: the model is loaded AND the online store answers, in time,
      # with rows from this image's build. Liveness stays on /healthz, which does not touch the
      # store, so a store outage degrades to the popularity fallback instead of restart loops.
      startup_probe {
        http_get {
          path = "/readyz"
        }
        initial_delay_seconds = 5
        period_seconds        = 5
        failure_threshold     = 24
      }
      liveness_probe {
        http_get {
          path = "/healthz"
        }
        period_seconds = 30
      }
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  count    = var.public ? 1 : 0
  name     = google_cloud_run_v2_service.api.name
  location = google_cloud_run_v2_service.api.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
