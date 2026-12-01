use std log

def run-duck [--duck-db-path: path]: string -> nothing {
  $in | do --capture-errors {$in | ^duckdb -bail $duck_db_path}
}

export def main [--duck-db-path: path = "data/caption.db"] {
  log info "Starting VQA dataset creation"
  log info "Starting with preparation for classification questions"
  open vqa/classification_questions.sql | run-duck --duck-db-path $duck_db_path
  log info "Classification finished"
  log info "Starting with preparation for area questions"
  open vqa/area_questions.sql | run-duck --duck-db-path $duck_db_path
  log info "Area finished"
  log info "Starting with preparation for touching questions"
  open vqa/touching_questions.sql | run-duck --duck-db-path $duck_db_path
  log info "Touching finished"
  log info "Starting with preparation for bounding box questions"
  open vqa/bounding_box_questions.sql | run-duck --duck-db-path $duck_db_path
  log info "Bounding box finished"
  log info "Starting with preparation for relative position questions"
  open vqa/relative_position_questions.sql | run-duck --duck-db-path $duck_db_path
  log info "Relative position finished"
  log info "Starting with preparation for point referring grounding questions"
  open vqa/grounding_point_to_bounding_box.sql | run-duck --duck-db-path $duck_db_path
  log info "Point referring grounding finished"
  log info "Finished creation of VQA data!"
  log info "Check the VQA data against earlier runs"
  open vqa/checksum_test.sql | run-duck --duck-db-path $duck_db_path
  log info "Checksum test finished"
}
