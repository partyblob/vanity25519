// RFC 7748 test vectors for X25519 base-point multiplication.
// Run with:  cargo test
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc7748_alice() {
        let table = build_table();
        // Alice's private key from RFC 7748 §6.1
        let priv_hex = "77076d0a7318a57d3c16c17251b26645098c5a3f9084f3ae0d32ff7c9e4e1fe9";
        let priv_bytes: Vec<u8> = (0..32).map(|i| {
            u8::from_str_radix(&priv_hex[i*2..i*2+2], 16).unwrap()
        }).collect();
        let mut priv_key = [0u8; 32];
        priv_key.copy_from_slice(&priv_bytes);

        let pub_key = x25519_base(&table, &priv_key);

        let expected_hex = "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a";
        let expected: Vec<u8> = (0..32).map(|i| {
            u8::from_str_radix(&expected_hex[i*2..i*2+2], 16).unwrap()
        }).collect();

        assert_eq!(&pub_key[..], &expected[..],
            "RFC 7748 Alice: got {:?}, expected {:?}",
            pub_key.iter().map(|b| format!("{:02x}", b)).collect::<Vec<_>>().join(""),
            expected_hex,
        );
    }
}
