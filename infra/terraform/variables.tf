variable "project_id" {
  description = "GCP project to deploy into."
  type        = string
}

variable "region" {
  description = "Region for Artifact Registry and Cloud Run."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  type    = string
  default = "recommender"
}

variable "image_tag" {
  description = "Tag of the image pushed to Artifact Registry (see README)."
  type        = string
  default     = "latest"
}

variable "max_instances" {
  description = "Upper bound on instances; caps cost under load."
  type        = number
  default     = 3
}

variable "public" {
  description = "Allow unauthenticated requests (a public demo)."
  type        = bool
  default     = true
}
