import argparse
import time
import sys
from google import genai
from google.genai.errors import ClientError

def generate_with_retries(client, prompt, model="gemini-2.0-flash",
                          max_attempts=5, initial_delay=1.0, debug=False):
    attempt = 0
    delay = initial_delay

    while attempt < max_attempts:
        attempt += 1
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
            )
            return resp  # success
        except ClientError as e:
            # e contains valuable info: e.status_code, e.response_json, etc.
            status = getattr(e, "status_code", None)
            resp_json = getattr(e, "response_json", None)

            if debug:
                print(f"[DEBUG] attempt={attempt} status={status} error_payload={resp_json}", file=sys.stderr)

            # If it's a 429, retry with exponential backoff
            if status == 429 or (resp_json and resp_json.get("error", {}).get("code") == 429):
                if attempt >= max_attempts:
                    # re-raise or return the error information
                    raise
                # jittered backoff
                sleep_time = delay + (0.1 * attempt)
                print(f"Rate/Quota limit hit (429). Retry {attempt}/{max_attempts} after {sleep_time:.1f}s...", file=sys.stderr)
                time.sleep(sleep_time)
                delay *= 2
                continue
            else:
                # non-retryable error: raise to let caller handle
                raise

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", help="Prompt to send to Gemini")
    parser.add_argument("--debug", action="store_true", help="Print raw API response / errors")
    parser.add_argument("--model", default="gemini-2.0-flash", help="Model to use")
    args = parser.parse_args()

    # Replace with your API key if needed
    client = genai.Client(api_key="AIzaSyD_6euL8nw87rvXtFQzIJaf9Xm-inHa9cg")

    try:
        response = generate_with_retries(client, args.prompt, model=args.model, debug=args.debug)
    except ClientError as e:
        status = getattr(e, "status_code", None)
        resp_json = getattr(e, "response_json", None)
        print("\n=== REQUEST FAILED ===\n", file=sys.stderr)
        print(f"Status code: {status}", file=sys.stderr)
        if resp_json:
            # show the server message if present
            err_msg = resp_json.get("error", {}).get("message") if isinstance(resp_json, dict) else str(resp_json)
            print(f"Server message: {err_msg}", file=sys.stderr)
            if args.debug:
                print("\nFull error payload (debug):", file=sys.stderr)
                print(resp_json, file=sys.stderr)
        else:
            print("No detailed server response available.", file=sys.stderr)

        print("\nPossible actions:", file=sys.stderr)
        print("- Wait a few minutes and try again (quota may reset).", file=sys.stderr)
        print("- Check Google Cloud Console -> APIs & Services -> Quotas for Vertex/Generative AI.", file=sys.stderr)
        print("- Ensure billing is enabled for the project that owns the API key.", file=sys.stderr)
        print("- Use a different API key / project if available.", file=sys.stderr)
        sys.exit(1)

    # Success
    print("\n=== Generated Response ===\n")
    print(getattr(response, "text", str(response)))

    if args.debug:
        print("\n=== Raw Response (debug) ===\n")
        print(response)

if __name__ == "__main__":
    main()
