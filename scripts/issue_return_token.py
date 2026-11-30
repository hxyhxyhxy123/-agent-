"""Run locally as the database operator: python -m scripts.issue_return_token customer 103018"""
import argparse

from app.db import init_database
from app.services.returns import issue_token


def main():
    parser = argparse.ArgumentParser(description="Issue a credential for the returns workspace")
    parser.add_argument("role", choices=["customer", "reviewer"])
    parser.add_argument("subject")
    args = parser.parse_args()
    init_database(seed_if_empty=False)
    print(issue_token(args.subject, args.role))


if __name__ == "__main__":
    main()
