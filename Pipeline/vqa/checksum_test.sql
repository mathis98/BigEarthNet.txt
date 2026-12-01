set
    threads=1;

with
    area_checksums as (
        SELECT sha256(list(COLUMNS(*))::VARCHAR) FROM (SELECT * FROM out_area_questions ORDER BY ALL)
    )
select
    case
        when
            patch_id = '0938ad066a1a9ecc037495b8cf12f6c37748a06ffe452eceefd6f243c919f19c' and
            lbl_19 = 'db1089c589fa81d1d473e554b99adfcef6d81f4421a2f0d2914f6a0cf3a34da0' and
            abs_area = '3528a8edb7019f17893096ef11cdda918a71603ae6099155f3fa0f0771b85577' and
            rel_area = '74ff1377838b0c1b41f34a453aaae212cfb7dfb515ad64d73a2f1d0710f20212' and
            num_geoms = '7e5a486b0416c447a87a4edc8df732177c10988fd61d5ba952baea17b5cf9dbe' and
            lower_bound = 'ce348dd1dc4d417299575c5eb47bd04bf5500c75b440c5c23622b9e0d687652a' and
            upper_bound = '990de99b089d98c916177e1867de65242580a64ebba872a537bcb3c1b9d42edb' and
            answer = '7da81c64aa6b0c4c1257e8653dc687005fec8021947a81ba6ee6fedbb3d320df' and
            difficulty = '99472f34a7361475c7a94e01291a7328c9fcb97e42fde5363d56b8bf4335e2f5'
        then '✅ reproduced the result from an earlier run'
        else error('❌ did not reproduce the result from an earlier run for area_questions')
    end as area_questions_checksum_test
from area_checksums;

with
    patch_geom_bb_checksums as (
        SELECT sha256(list(COLUMNS(*))::VARCHAR) FROM (SELECT * FROM patch_geom_bb ORDER BY ALL)
    )
select
    case
        when
            patch_id = '811c28fc87f07a1620bb6b727991e1589522af47fa074402e9ed7fddfa41d93c' and
            lbl_19 = '84629b2c4e8929596d71a8693f2f0e564e161c7fcb0e30e944717f818bd8e2eb' and
            geom_idx = '4c0e8cd9128ee8dc957533fa715950bff0052612271a6f23f159586cb0a8be7e' and
            bb_top_left_x_rel = 'f2f2c4d6aac84825817c7948a817ba012a53ba79eb9d31446b10f2762bdb078e' and
            bb_top_left_y_rel = '2a8cc05195c4715520e4efb7db1ac33c809d42a56a41c8361512cadb64e8394f' and
            bb_bottom_right_x_rel = '0897644dca3d0e8796b1152ba90160ec262d00075edf6723d9fcbbcc3efe2fe9' and
            bb_bottom_right_y_rel = '02119d90db39c52aa1e8a1ed1f2d0c820d5942c4fce6201c822e094de0b7609e' and
            is_max_area = 'fa32ea787ab1c56031860740a578a59b2a33606a09dcda254efef52af5a71850' and
            is_min_area = 'bb670b16e234b01f91eab7613461761d4eee4054d40fdd4a94c440592456dcbe'
        then '✅ reproduced the result from an earlier run'
        else error('❌ did not reproduce the result from an earlier run for patch_geom_bb')
    end as patch_geom_bb_checksum_test
from patch_geom_bb_checksums;

with
    out_classification_questions_checksums as (
        SELECT sha256(list(COLUMNS(*))::VARCHAR) FROM (SELECT * FROM out_classification_questions ORDER BY ALL)
    )
select
    case
        when
            patch_id = '0c9692d2e94e7195a7cbdaea1ad0da1b293857a2c65fb6728e58150c470718f8' and
            lbl_19 = 'a9c899dbc82be1a25c848573fc33fbf75d74826d27e822cd92967f027643061e' and
            answer = 'e9f1bfe636c3e893fad01c9682f3dc871d6dc40f3a6a18dd232f2668c76ee642' and
            difficulty = '851656f2eb9bacee91445d4287b9be506121ed905d00e7017c102ef7c65fa06f'
        then '✅ reproduced the result from an earlier run'
        else error('❌ did not reproduce the result from an earlier run for out_classification_questions')
    end as out_classification_questions_checksum_test
from out_classification_questions_checksums;

with
    grounding_point_to_bb_checksums as (
        SELECT sha256(list(COLUMNS(*))::VARCHAR) FROM (SELECT * FROM grounding_point_to_bb ORDER BY ALL)
    )
select
    case
        when
            patch_id = '18ac68add757a74ddadf53c033b73c444c52c416d1f4c977fdd2a50eedf0470e' and
            lbl_19 = '775312a815335244636985245bb5ce66f77bae29fcfdeb3492f20818d5de77be' and
            geom_idx = '5bd612c1bfc4f537c034bc554d4878e704d9f41e66d081eb39ff883948ff24d5' and
            bb_top_left_x_rel = '4350fd28d86e3eab717c6d7c9dc78b7e3f5508e74470f4bfd228b4d0ed22292c' and
            bb_top_left_y_rel = '65ff66997e1f32533a74a3f13bd66d13ae3c1ef87b0f3c3101ca2c1f09eda7b9' and
            bb_bottom_right_x_rel = 'de54ced2546586db7ff257ddfda7e9c0da927bfd54e8bf180f6bf58ba977df35' and
            bb_bottom_right_y_rel = '4c0273c30dc8a16d9265d119117d9ac6997109120f5999949e6433630935bb1c' and
            ref_point_x_rel = '243bd854b620b760bcf6c112559c0215c84566c758cb0ab24223a8bc69b9e462' and
            ref_point_y_rel = 'c08c2696014a4d64085adc08a639a2d852640bd3422ce8f0d369ec8cad164b1d'
        then '✅ reproduced the result from an earlier run'
        else error('❌ did not reproduce the result from an earlier run for grounding_point_to_bb')
    end as grounding_point_to_bb_checksum_test
from grounding_point_to_bb_checksums;

with
    relative_position_checksums as (
        SELECT sha256(list(COLUMNS(*))::VARCHAR) FROM (SELECT patch_id, lbl_19_origin, lbl_19_target, relative_position, difficulty, list_sort (hard_similar_targets, 'ASC', 'NULLS LAST') AS hard_similar_targets, list_sort (hard_similar_origins, 'ASC', 'NULLS LAST') AS hard_similar_origins FROM out_relative_position_questions ORDER BY ALL)
    )
select
    case
        when
            patch_id = '12bec6baaaa5b8b12892f61c5c3e8d8ec4078c875c260d1b08d3d70a1bb2e5b7' and
            lbl_19_origin = '6ec8f132d4921a55ec7ac77af77c6e88dc0ff2a501749765aa5f75f213ca8e70' and
            lbl_19_target = '96a1e6c7923954ca49a0255e891faee0f8bb10cdb47c335e18bafced098ef767' and
            relative_position = 'cce6a2949f2932829889bb7587a4bf6631b641e7596435fa8a1c4462de90e263' and
            difficulty = '0933174610b8db4f2d4cc8712c232805e4cc1a46b1e56c34eb756d1f9d9aa2b0' and
            hard_similar_targets = 'fb4e01655fd54dc5f12cc461d87c585b78a7d96bdf78332150648e3a9f39fc4f' and
            hard_similar_origins = 'e65a895755d06312520ce017797b7fe382537f25b97763ba0e8a4cfcd16b91f5'
        then '✅ reproduced the result from an earlier run'
        else error('❌ did not reproduce the result from an earlier run for out_relative_position_questions')
    end as relative_position_checksum_test
from relative_position_checksums;

with
    touching_checksums as (
        SELECT sha256(list(COLUMNS(*))::VARCHAR) FROM (SELECT * FROM out_touching_questions ORDER BY ALL)
    )
select
    case
        when
            patch_id = '86a1b6e424b022a7bdd5dfbcf6ef97020375361bb0436c3dea1ea4396327d420' and
            l_lbl_19 = '35174a9c331804e4b262dd4a34f314bf139e3b4ab41f4474d9fd9831c88e4835' and
            r_lbl_19 = 'd612d150e6abe70a92a28ed147167212bd8e25c7c2b6ec823ad60a68573895aa' and
            difficulty = '4cda466c918750b1f0c54f4f62c672b16b044781447ec4ea8675d3615bba8b8e' and
            answer = '2a1a2ad7416fb801bb32f0320ac5e655507042232d297f2730c0aa83b8fd4002'
        then '✅ reproduced the result from an earlier run'
        else error('❌ did not reproduce the result from an earlier run for out_touching_questions')
    end as touching_checksum_test
from touching_checksums;

reset threads;