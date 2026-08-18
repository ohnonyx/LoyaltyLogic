"""
The 8 mandatory schema categories + facet-specific query templates, and
build_query_plan() which turns a list of programs/facets into the actual
search query strings to run. Ported unchanged from the notebook's Cell 3.
"""

SCHEMA_QUERY_TEMPLATES = {
    "program_basics": "{program} loyalty program brand type geography countries members membership count",
    "tier_system": "{program} tier structure qualification criteria benefits status levels",
    "earn_mechanics": "{program} earn rate points per dollar bonus categories non-transactional",
    "burn_mechanics": "{program} redemption options point value cents per point expiry policy",
    "partnerships": "{program} transfer partners earn burn airline hotel credit card",
    "digital_experience": "{program} mobile app rating personalization gamification features",
    "member_sentiment": "{program} member reviews complaints praise ratings community",
    "competitive_position": "{program} differentiators weaknesses vs competitors unique benefits",
}

FACET_QUERY_TEMPLATES = {
    # --- earn_mechanics facets ---
    "bonus_category_spend": "{program} bonus points category dining gas groceries spend",
    "non_transactional_earn": "{program} earn points without spending survey referral social",
    "credit_card_multiplier": "{program} credit card points multiplier bonus earn rate",
    "promotional_earn_events": "{program} promotion bonus points limited time campaign",
    "cashback_rate": "{program} cashback rate points value cents redemption",

    # --- burn_mechanics facets ---
    "hotel_stay_redemption": "{program} hotel stay redemption points required room type",
    "room_upgrade_value": "{program} room upgrade points suite redemption value",
    "dining_redemption": "{program} dining redemption restaurant points value",
    "merchandise_redemption": "{program} merchandise gift card redemption points value",
    "experience_redemption": "{program} experiences events concerts redemption points",
    "point_expiry_policy": "{program} points expiry expiration policy inactive",
    "minimum_redemption_threshold": "{program} minimum points required redemption threshold",

    # --- partnerships facets ---
    "airline_transfer_partners": "{program} airline transfer partners ratio miles",
    "hotel_transfer_partners": "{program} hotel partner brands transfer points",
    "retail_shopping_partners": "{program} retail shopping partner earn points",
    "dining_partners": "{program} restaurant dining partner network points",
    "rideshare_delivery_partners": "{program} rideshare delivery partner Uber DoorDash points",
    "financial_partners": "{program} bank credit card financial partner points",

    # --- tier_system / status facets ---
    "status_match": "{program} elite status match airline frequent flyer program",
    "lifetime_status": "{program} lifetime elite status requirements permanent",
    "tier_qualification_speed": "{program} status challenge fast track qualify faster",
    "tier_benefit_generosity": "{program} elite tier benefits comparison value",

    # --- frequent-flyer-adjacent facets ---
    "lounge_access": "{program} airport lounge access membership benefit",
    "flight_upgrades": "{program} complimentary flight upgrade cabin status",
    "companion_benefits": "{program} companion ticket benefit elite tier travel",
    "priority_boarding_checkin": "{program} priority boarding check-in elite benefit",
    "baggage_benefits": "{program} free checked bag baggage allowance elite",
    "mileage_expiry_policy": "{program} miles expiration expiry policy inactivity",
    "codeshare_partner_earning": "{program} codeshare partner airline earn miles credit",
    "seat_upgrade_priority": "{program} seat upgrade priority waitlist elite status",
    "award_flight_availability": "{program} award flight availability redemption seats",
    "geographic_availability": "{program} countries available operates which regions worldwide",

    # --- digital_experience facets ---
    "mobile_app_quality": "{program} mobile app rating review features",
    "personalization_features": "{program} personalization recommendations app features",
    "gamification_features": "{program} gamification challenges badges app engagement",
    "booking_flexibility": "{program} booking cancellation change policy flexibility",

    # --- member_sentiment facets ---
    "customer_service_quality": "{program} customer service support quality reviews",
    "redemption_ease_complaints": "{program} redemption difficulty complaints reviews",
    "value_perception": "{program} points value worth it member opinion",

    # --- competitive_position / persona-driven facets ---
    "luxury_experience": "{program} luxury experience premium benefits exclusive access",
    "business_travel_value": "{program} business travel value corporate benefits",
    "family_benefits": "{program} family travel companion children benefits",
    "budget_traveler_value": "{program} budget value affordable everyday traveler",
    "sustainability_program": "{program} sustainability carbon offset eco friendly program",

    # --- restaurant / dining-program facets ---
    "restaurant_punch_card_value": "{program} punch card buy one get one free rewards",
    "exclusive_menu_access": "{program} exclusive menu early access chef table members",
    "reservation_priority": "{program} priority reservation guaranteed booking members",
    "birthday_or_anniversary_perk": "{program} birthday anniversary free reward perk",
    "delivery_app_integration": "{program} delivery app integration order rewards points",

    # --- automotive / EV-program facets ---
    "ev_charging_rewards": "{program} EV charging credits free discounted rewards",
    "service_discount_value": "{program} service maintenance discount rewards program",
    "roadside_assistance_perk": "{program} roadside assistance complimentary benefit",
    "fuel_rewards_rate": "{program} fuel gas rewards rate cents per gallon",
    "vehicle_upgrade_or_loaner_perk": "{program} vehicle upgrade loaner car benefit",

    # --- generic retail / cross-domain facets ---
    "tiered_discount_value": "{program} tier discount percentage value benefit",
    "free_shipping_threshold": "{program} free shipping threshold tier benefit",
    "signup_bonus_value": "{program} signup bonus new member welcome offer",
    "referral_bonus_value": "{program} referral bonus refer a friend points",
    "point_transfer_flexibility": "{program} transfer points to another member family friend",
    "charitable_donation_option": "{program} donate points charity option",
    "online_shopping_portal": "{program} online shopping portal earn points partners",
    "early_access_sales": "{program} early access sale exclusive member shopping window",

    # --- banking / fintech facets ---
    "statement_credit_value": "{program} statement credit value annual benefit",
    "annual_fee_value_ratio": "{program} annual fee worth it value benefits comparison",
    "purchase_protection_benefits": "{program} purchase protection extended warranty benefit",

    # --- grocery / CPG facets ---
    "grocery_points_rate": "{program} grocery supermarket points rate earn rewards",
    "subscription_bundling": "{program} subscription bundle discount membership perks",

    # --- entertainment / streaming facets ---
    "streaming_bundle_value": "{program} streaming service bundle discount included",
    "event_ticket_access": "{program} event ticket presale access concert sports members",

    # --- coalition / cross-brand facets ---
    "coalition_partner_breadth": "{program} coalition partner brands network breadth",
    "point_pooling": "{program} pool points combine family household account",
}
# NOTE: keys here must stay in sync with KNOWN_FACETS in query_understanding.py.
# When new_facet_suggested gets adopted, add it to BOTH places.


def build_query_plan(programs: list, facets: list) -> dict:
    """
    Returns: { program: { 'core': {category: query}, 'facets': {facet: query} } }

    A facet with no matching template is skipped with a warning rather
    than silently dropped, so a sync gap between KNOWN_FACETS and
    FACET_QUERY_TEMPLATES surfaces immediately instead of quietly losing data.
    """
    plan = {}

    for program in programs:
        core_queries = {
            category: template.format(program=program)
            for category, template in SCHEMA_QUERY_TEMPLATES.items()
        }

        facet_queries = {}
        for facet in facets:
            template = FACET_QUERY_TEMPLATES.get(facet)
            if template is None:
                print(f"  WARNING: no query template for facet '{facet}' -- skipping.")
                continue
            facet_queries[facet] = template.format(program=program)

        plan[program] = {"core": core_queries, "facets": facet_queries}

    return plan