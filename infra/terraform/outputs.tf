output "url" {
  value = google_cloud_run_v2_service.api.uri
}

output "image" {
  description = "Push the API image here before `terraform apply`."
  value       = local.image
}
