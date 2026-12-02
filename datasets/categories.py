# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Fixed 20x20 category/value vocabulary for ANDOR.

Auto-generated from the ANDOR spec. Do not edit by hand; regenerate
if the vocabulary changes. Order is significant (category index = position).
"""

CATEGORY_ORDER = [
    'brand',
    'color',
    'garment_type',
    'material',
    'texture',
    'fit',
    'size_range',
    'sleeve_length',
    'neckline_collar',
    'closure',
    'pattern',
    'occasion',
    'season',
    'weather',
    'price_tier',
    'care',
    'sustainability',
    'style',
    'target_user',
    'accessory_compatibility',
]

CATEGORY_LABELS = {
    'brand': 'Brand',
    'color': 'Color',
    'garment_type': 'Garment type',
    'material': 'Material',
    'texture': 'Texture',
    'fit': 'Fit',
    'size_range': 'Size range',
    'sleeve_length': 'Sleeve length',
    'neckline_collar': 'Neckline or collar',
    'closure': 'Closure',
    'pattern': 'Pattern',
    'occasion': 'Occasion',
    'season': 'Season',
    'weather': 'Weather suitability',
    'price_tier': 'Price tier',
    'care': 'Care instruction',
    'sustainability': 'Sustainability',
    'style': 'Style',
    'target_user': 'Target user',
    'accessory_compatibility': 'Accessory compatibility',
}

CATEGORY_VALUES = {
    'brand': [
        'aria_wear', 'loom_lab', 'nova_stitch', 'urban_thread', 'casa_cloth',
        'vivid_line', 'metro_loft', 'cotton_cove', 'highland_mode', 'echo_apparel',
        'amber_lane', 'silver_loom', 'blue_ridge', 'prism_attire', 'cedar_fashion',
        'moss_and_mill', 'velvet_arc', 'northbay_style', 'riverloom', 'solara_studio',
    ],
    'color': [
        'black', 'white', 'navy', 'charcoal', 'cream',
        'beige', 'brown', 'red', 'burgundy', 'pink',
        'lavender', 'purple', 'blue', 'teal', 'green',
        'olive', 'yellow', 'orange', 'silver', 'gold',
    ],
    'garment_type': [
        't_shirt', 'shirt', 'blouse', 'sweater', 'cardigan',
        'hoodie', 'jacket', 'coat', 'dress', 'skirt',
        'trousers', 'jeans', 'shorts', 'blazer', 'vest',
        'jumpsuit', 'kurta', 'tunic', 'leggings', 'scarf',
    ],
    'material': [
        'cotton', 'linen', 'wool', 'silk', 'denim',
        'polyester', 'nylon', 'rayon', 'viscose', 'leather',
        'suede', 'fleece', 'cashmere', 'bamboo', 'modal',
        'spandex', 'canvas', 'corduroy', 'satin', 'chiffon',
    ],
    'texture': [
        'smooth', 'ribbed', 'waffle', 'brushed', 'quilted',
        'pleated', 'sheer', 'structured', 'crinkled', 'soft',
        'rugged', 'lightweight', 'heavyweight', 'stretch', 'breathable',
        'insulated', 'matte', 'glossy', 'embroidered', 'beaded',
    ],
    'fit': [
        'slim', 'regular', 'relaxed', 'oversized', 'tailored',
        'cropped', 'longline', 'high_waist', 'low_rise', 'straight',
        'tapered', 'bootcut', 'flared', 'boxy', 'athletic',
        'maternity', 'petite', 'plus', 'loose', 'compression',
    ],
    'size_range': [
        'xs', 'small', 'medium', 'large', 'xl',
        'xxl', 'petite_size', 'tall_size', 'plus_size', 'one_size',
        'kids', 'toddler', 'junior', 'maternity_size', 'unisex_size',
        'eu_36', 'eu_38', 'eu_40', 'eu_42', 'eu_44',
    ],
    'sleeve_length': [
        'sleeveless', 'short_sleeve', 'cap_sleeve', 'elbow_sleeve', 'three_quarter_sleeve',
        'long_sleeve', 'raglan_sleeve', 'balloon_sleeve', 'puff_sleeve', 'bishop_sleeve',
        'dolman_sleeve', 'cuffed_sleeve', 'rolled_sleeve', 'adjustable_sleeve', 'detachable_sleeve',
        'strapless', 'spaghetti_strap', 'halter', 'one_shoulder', 'kimono_sleeve',
    ],
    'neckline_collar': [
        'crew_neck', 'v_neck', 'scoop_neck', 'boat_neck', 'turtleneck',
        'mock_neck', 'collared', 'mandarin_collar', 'peter_pan_collar', 'shawl_collar',
        'notch_lapel', 'hooded', 'square_neck', 'sweetheart_neck', 'halter_neck',
        'wrap_neck', 'off_shoulder', 'henley_neck', 'zip_neck', 'polo_collar',
    ],
    'closure': [
        'pullover', 'button_front', 'zip_front', 'snap_button', 'hook_eye',
        'tie_front', 'wrap_tie', 'drawstring', 'elastic_waist', 'buckle',
        'velcro', 'toggle', 'magnetic_closure', 'hidden_zip', 'side_zip',
        'back_zip', 'lace_up', 'clasp', 'no_closure', 'double_breasted',
    ],
    'pattern': [
        'solid', 'striped', 'checked', 'plaid', 'floral',
        'geometric', 'polka_dot', 'animal_print', 'paisley', 'abstract',
        'colorblock', 'tie_dye', 'ombre', 'herringbone', 'houndstooth',
        'camo', 'graphic', 'embroidered_pattern', 'jacquard', 'lace_pattern',
    ],
    'occasion': [
        'casual', 'office', 'party', 'wedding', 'travel',
        'workout', 'lounge', 'beach', 'festival', 'formal',
        'semi_formal', 'outdoor', 'school', 'date_night', 'interview',
        'ceremony', 'hiking', 'commute', 'dinner', 'resort',
    ],
    'season': [
        'spring', 'summer', 'autumn', 'winter', 'monsoon',
        'year_round', 'holiday', 'festive', 'transitional', 'cold_weather',
        'hot_weather', 'humid_weather', 'dry_weather', 'windy_weather', 'evening',
        'daytime', 'vacation', 'back_to_school', 'festive_winter', 'rainy_day',
    ],
    'weather': [
        'breathable_hot', 'insulated_cold', 'water_resistant', 'waterproof', 'windproof',
        'quick_dry', 'moisture_wicking', 'thermal', 'uv_protective', 'lightweight_layer',
        'heavy_layer', 'rain_ready', 'snow_ready', 'humid_friendly', 'wrinkle_resistant',
        'stain_resistant', 'odor_resistant', 'packable', 'sun_safe', 'cozy',
    ],
    'price_tier': [
        'budget', 'value', 'midrange', 'premium', 'luxury',
        'outlet', 'sale', 'under_25', 'under_50', 'under_100',
        'investment', 'affordable_luxury', 'designer', 'student_friendly', 'workwear_basic',
        'capsule_wardrobe', 'limited_edition', 'handcrafted', 'imported', 'local_maker',
    ],
    'care': [
        'machine_wash', 'hand_wash', 'dry_clean', 'tumble_dry_low', 'line_dry',
        'wrinkle_free', 'iron_low', 'no_iron', 'delicate_cycle', 'colorfast',
        'pre_shrunk', 'wash_cold', 'spot_clean', 'bleach_free', 'easy_care',
        'quick_clean', 'steam_only', 'wash_inside_out', 'dry_flat', 'low_maintenance',
    ],
    'sustainability': [
        'organic', 'recycled', 'fair_trade', 'vegan', 'cruelty_free',
        'low_water', 'natural_dye', 'biodegradable', 'upcycled', 'carbon_neutral',
        'locally_made', 'repairable', 'durable', 'plastic_free', 'responsibly_sourced',
        'slow_fashion', 'ethically_made', 'renewable_fiber', 'secondhand', 'zero_waste',
    ],
    'style': [
        'minimalist', 'classic', 'bohemian', 'streetwear', 'sporty',
        'preppy', 'vintage', 'modern', 'elegant', 'edgy',
        'romantic', 'professional', 'chic', 'rustic', 'glam',
        'utilitarian', 'artsy', 'casual_style', 'formal_style', 'resort_style',
    ],
    'target_user': [
        'women', 'men', 'unisex', 'teens', 'kids',
        'toddlers', 'maternity_user', 'petite_user', 'tall_user', 'plus_user',
        'athletes', 'professionals', 'travelers', 'students', 'seniors',
        'dancers', 'hikers', 'office_workers', 'party_goers', 'minimalists',
    ],
    'accessory_compatibility': [
        'belt_friendly', 'scarf_pairing', 'blazer_layering', 'sneaker_match', 'boot_match',
        'heel_match', 'handbag_match', 'cap_match', 'jewelry_pairing', 'watch_pairing',
        'backpack_friendly', 'travel_bag_friendly', 'gym_bag_friendly', 'raincoat_layer', 'cardigan_layer',
        'coat_layer', 'leggings_pairing', 'denim_pairing', 'formal_shoe_match', 'sandal_match',
    ],
}

NUM_CATEGORIES = len(CATEGORY_ORDER)
NUM_VALUES_PER_CATEGORY = 20

# Basic integrity checks executed at import time.
assert NUM_CATEGORIES == 20
assert all(len(CATEGORY_VALUES[c]) == NUM_VALUES_PER_CATEGORY for c in CATEGORY_ORDER)
assert set(CATEGORY_VALUES) == set(CATEGORY_ORDER) == set(CATEGORY_LABELS)
assert all(len(set(CATEGORY_VALUES[c])) == NUM_VALUES_PER_CATEGORY for c in CATEGORY_ORDER)
