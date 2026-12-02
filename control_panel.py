from urllib.parse import urlparse, parse_qs

# --- control panel state (read by tracker_util) ---
twist = True                            # True folds the polygon into a bowtie
enabled = {4: True, 8: True, 12: True}   # thumb, index, middle fingertips


def set_tip(tip, on):
    if tip in enabled:
        enabled[tip] = on


def set_twist(on):
    global twist
    twist = on


def handle(handler):
    u = urlparse(handler.path)
    q = parse_qs(u.query)
    try:
        if u.path == "/twist":
            set_twist(q["on"][0] == "1")
        elif u.path == "/set":
            set_tip(int(q["tip"][0]), q["on"][0] == "1")
        else:
            return False
    except (KeyError, ValueError):
        handler.send_error(400)
        return True
    handler.send_response(204)
    handler.end_headers()
    return True