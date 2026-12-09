"""Experimental escalation of an existing image-Up consistency warning.

The original Kabsch, scale, focal and depth bounds are unchanged. Selection
uses the pre-existing quality warnings, never camera references or filenames.
"""
from .oriented_origin_selection import select_oriented_fallback

def select_low_confidence_origin(baseline,landmarks,pixels,focal,size,vertical):
    selected=select_oriented_fallback(baseline,landmarks,pixels,focal,size,vertical)
    policy={'version':'low_confidence_image_up_escalation_v1',
            'trigger_warning':'POSE_DISAGREES_WITH_IMAGE_VERTICAL',
            'requires_accepted_image_vertical':True,'requires_existing_oriented_candidate_gates':True,
            'requires_smaller_up_disagreement':True,'camera_reference_used':False,
            'focal_GPS_pixels_height_inputs_changed':False,'original_kabsch_changed':False}
    selected['experimental_quality_policy']=policy
    selected['low_confidence_escalation_attempted']=False
    quality=baseline.get('pose_quality') or {}
    warnings=quality.get('warnings') or []
    if not baseline['pose_accepted'] or 'POSE_DISAGREES_WITH_IMAGE_VERTICAL' not in warnings:
        return selected
    if not vertical or not vertical.get('accepted'):
        selected['escalation_unresolved_reason']='NO_ACCEPTED_IMAGE_VERTICAL'
        return selected
    selected['low_confidence_escalation_attempted']=True
    # Reuse the existing candidate construction and its fixed acceptance gates.
    attempt=select_oriented_fallback({**baseline,'pose_accepted':False},landmarks,pixels,focal,size,vertical)
    selected['escalation_candidate']=attempt
    previous=quality.get('image_vertical_disagreement_deg')
    candidate=attempt.get('oriented_candidate') or {}
    current=candidate.get('up_disagreement_deg')
    if attempt['pose_accepted'] and previous is not None and current is not None and current<previous:
        attempt['baseline_pose_accepted']=True
        attempt['selected_branch']='image_up_augmented_svd_low_confidence'
        attempt['selection_reason']='EXISTING_VERTICAL_WARNING_AND_ACCEPTED_MORE_CONSISTENT_DIRECTION_SVD'
        attempt['experimental_quality_policy']=policy
        attempt['low_confidence_escalation_attempted']=True
        attempt['original_up_disagreement_deg']=previous
        return attempt
    selected['escalation_unresolved_reason']='NO_ACCEPTED_CANDIDATE_WITH_SMALLER_UP_DISAGREEMENT'
    return selected
