import unittest

from scripts.prepare_corpus import canonical_license


class CanonicalLicenseTests(unittest.TestCase):
    def test_parses_versioned_creative_commons_urls_in_dataset_metadata(self):
        self.assertEqual(
            canonical_license(
                "Creative Commons - Attribution - "
                "https://creativecommons.org/licenses/by/4.0/"
            ),
            "cc-by-4.0",
        )
        self.assertEqual(
            canonical_license(
                "Creative Commons - Attribution-ShareAlike - "
                "https://creativecommons.org/licenses/by-sa/4.0/"
            ),
            "cc-by-sa-4.0",
        )
        self.assertEqual(
            canonical_license(
                "Creative Commons - Zero - "
                "https://creativecommons.org/publicdomain/zero/1.0/"
            ),
            "cc0-1.0",
        )

    def test_does_not_guess_missing_license_version(self):
        self.assertEqual(canonical_license("CC BY"), "cc-by")
        self.assertEqual(canonical_license("Creative Commons Attribution"), "creative-commons-attribution")

    def test_does_not_guess_public_domain_jurisdiction(self):
        self.assertEqual(canonical_license("Public Domain"), "public-domain")
        self.assertEqual(canonical_license("Public Domain (US)"), "public-domain-us")
        self.assertEqual(canonical_license("public-domain-us"), "public-domain-us")

    def test_keeps_existing_exact_spdx_aliases(self):
        cases = {
            "MIT License": "mit",
            "Apache License 2.0": "apache-2.0",
            "BSD 2-Clause License": "bsd-2-clause",
            "BSD 3-Clause License": "bsd-3-clause",
            "ISC License": "isc",
            "Zlib License": "zlib",
            "CC-BY-4.0": "cc-by-4.0",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(canonical_license(value), expected)

    def test_non_string_and_empty_values_fail_closed(self):
        self.assertEqual(canonical_license(None), "")
        self.assertEqual(canonical_license("   "), "")


if __name__ == "__main__":
    unittest.main()
