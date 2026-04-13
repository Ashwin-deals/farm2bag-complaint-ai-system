import os
import smtplib
import socket
from email.message import EmailMessage

# Native .env parser navigating up from src/mailer.py to root
def load_local_env():
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ[k.strip()] = v.strip().strip("'\"")
load_local_env()

# Set timeout globally for socket connections to avoid hanging the network operations
socket.setdefaulttimeout(10)

def send_acknowledgement_email_sync(customer_email, ticket_id, category, assigned_team):
    """
    Synchronous function to dispatch SMTP email.
    Should be called within a thread from the backend to prevent blocking.
    """
    sender = os.environ.get("GMAIL_SENDER", "ashwin11evr@gmail.com")
    password = os.environ.get("GMAIL_APP_PASSWORD")

    if not password:
        print("[Mailer] Error: GMAIL_APP_PASSWORD not found in environment. Email not sent.")
        return False

    msg = EmailMessage()
    msg['Subject'] = f"Complaint Acknowledgement - {ticket_id}"
    msg['From'] = sender
    msg['To'] = customer_email

    content = f"""Dear Customer,

This is an acknowledgement that your complaint has been successfully received by the Farm2Bag support team.

Your request has been registered in our system with the following details:

Ticket ID: {ticket_id}
Category: {category}
Assigned Team: {assigned_team}

Our team will review your issue and get back to you shortly. If you need to follow up, please refer to the ticket ID mentioned above.

Thank you for your patience.

Best regards,
Farm2Bag Customer Support Team

----------------------------------------------------
This is an automated acknowledgement email. Please do not reply.
"""
    msg.set_content(content)

    try:
        # Use a timeout context and explicitly disconnect afterwards
        with smtplib.SMTP('smtp.gmail.com', 587, timeout=10) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)
        print(f"[Mailer] Successfully dispatched acknowledgement to: {customer_email}")
        return True
    except smtplib.SMTPAuthenticationError:
        print("[Mailer] Error: Authentication failed. Please check your App Password.")
        return False
    except (socket.timeout, TimeoutError):
        print("[Mailer] Error: SMTP connection timed out.")
        return False
    except Exception as e:
        print(f"[Mailer] Unexpected error during mailing: {e}")
        return False
