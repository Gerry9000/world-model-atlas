.PHONY: validate test test-validate

validate:
	@./scripts/validate.rs

test-validate:
	@cargo +nightly -Zscript test --manifest-path scripts/validate.rs

test: validate test-validate
