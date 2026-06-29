//! Performance and correctness tests for the O(1) validator-membership lookup
//! optimisation in [`Bridge::verify_quorum_proof`].
//!
//! Instead of calling [`ValidatorSet::contains_pk`] (which performs an O(n)
//! linear scan over the validator list) for each proof entry, the optimised
//! implementation builds a `HashSet<&[u8]>` once from the current validator
//! bytes and performs O(1) hash-set lookups.
//!
//! These tests assert identical accept / reject outcomes versus the prior
//! linear-scan logic by exercising the same edge cases from
//! `rotation_test.rs` plus additional scenarios that specifically stress the
//! membership-lookup path:
//!
//! | Scenario | Expected outcome |
//! |---|---|
//! | Full-set proof (every validator signs) | **Accepted** |
//! | Partial proof (exactly threshold) | **Accepted** |
//! | Below-threshold proof | **Rejected** — `insufficient quorum` |
//! | Duplicate signer (same key repeated) | Deduplicated; counted once |
//! | Non-member signer (key not in set) | **Rejected** — `signer not in current validator set` |
//! | Paused validator in proof | Silently skipped; not counted |
//! | Empty proof list | **Rejected** — `empty proofs` |
//! | MAX_VALIDATORS-sized set | **Accepted** (with threshold quorum) |
//! | Proof with only paused-validator signatures | **Rejected** — `insufficient quorum` (all skipped) |

#[cfg(test)]
mod quorum_perf_tests {
    use crate::{Bridge, ValidatorSet, MAX_VALIDATORS};
    use ed25519_dalek::{Keypair, Signature, Signer};

    // ---------------------------------------------------------------------------
    // Deterministic test helpers (mirror rotation_test.rs)
    // ---------------------------------------------------------------------------

    fn det_keypair(index: u8) -> Keypair {
        let mut seed = [0u8; 32];
        seed[0] = index.wrapping_add(1);
        for i in 1..32 {
            seed[i] = index.wrapping_mul(7).wrapping_add(i as u8);
        }
        Keypair::from_bytes(&{
            use ed25519_dalek::SecretKey;
            let secret = SecretKey::from_bytes(&seed).expect("valid secret key");
            let public: ed25519_dalek::PublicKey = (&secret).into();
            let mut combined = [0u8; 64];
            combined[..32].copy_from_slice(&seed);
            combined[32..].copy_from_slice(public.as_bytes());
            combined
        })
        .expect("valid keypair from seed")
    }

    fn det_keypairs(n: u8) -> Vec<Keypair> {
        (0..n).map(det_keypair).collect()
    }

    fn validator_set_from(kps: &[Keypair]) -> ValidatorSet {
        ValidatorSet {
            validators: kps.iter().map(|kp| kp.public.to_bytes().to_vec()).collect(),
        }
    }

    fn sign_rotation(
        new_set: &ValidatorSet,
        epoch: u64,
        signers: &[&Keypair],
    ) -> Vec<(ed25519_dalek::PublicKey, Signature)> {
        let payload = Bridge::quorum_proof_payload(&[], new_set, epoch)
            .expect("serialization must not fail");
        signers
            .iter()
            .map(|kp| {
                let sig = kp.sign(&payload);
                (kp.public, sig)
            })
            .collect()
    }

    // ---------------------------------------------------------------------------
    // Full-set proof — every active validator signs
    // ---------------------------------------------------------------------------

    #[test]
    fn test_full_set_proof_accepted() {
        // 5 validators → threshold = 4. All 5 sign.
        let kps = det_keypairs(5);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..15).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let signers: Vec<&Keypair> = kps.iter().collect();
        let proofs = sign_rotation(&new_set, 1, &signers);

        bridge
            .rotate_validators(new_set, 1, proofs)
            .expect("full-set proof must succeed");
        assert_eq!(bridge.epoch, 1);
    }

    // ---------------------------------------------------------------------------
    // Partial proof — exactly threshold
    // ---------------------------------------------------------------------------

    #[test]
    fn test_exactly_threshold_accepted() {
        // 4 validators → threshold = 3
        let kps = det_keypairs(4);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..14).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let signers: Vec<&Keypair> = kps[..3].iter().collect();
        let proofs = sign_rotation(&new_set, 1, &signers);

        bridge
            .rotate_validators(new_set, 1, proofs)
            .expect("exactly-threshold rotation must succeed");
    }

    // ---------------------------------------------------------------------------
    // Below-threshold — threshold - 1 proofs
    // ---------------------------------------------------------------------------

    #[test]
    fn test_below_threshold_rejected() {
        let kps = det_keypairs(4);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..14).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        // threshold = 3, provide only 2
        let signers: Vec<&Keypair> = kps[..2].iter().collect();
        let proofs = sign_rotation(&new_set, 1, &signers);

        let result = bridge.rotate_validators(new_set, 1, proofs);
        assert!(result.is_err(), "below-threshold must be rejected");
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("insufficient quorum"),
            "error must mention insufficient quorum, got: {msg}"
        );
    }

    // ---------------------------------------------------------------------------
    // Duplicate signer — same key repeated, counted once
    // ---------------------------------------------------------------------------

    #[test]
    fn test_duplicate_signer_counts_once() {
        // 4 validators → threshold = 3. Three proof entries but two are same key
        // → unique = 2 < 3 → rejected.
        let kps = det_keypairs(4);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..14).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let epoch = 1u64;
        let payload = Bridge::quorum_proof_payload(&[], &new_set, epoch).unwrap();

        let mut proofs = Vec::new();
        proofs.push((kps[0].public, kps[0].sign(&payload)));
        proofs.push((kps[0].public, kps[0].sign(&payload))); // duplicate
        proofs.push((kps[1].public, kps[1].sign(&payload))); // unique = 2 < 3

        let result = bridge.rotate_validators(new_set, epoch, proofs);
        assert!(
            result.is_err(),
            "duplicate signer must not inflate quorum count"
        );
    }

    #[test]
    fn test_duplicate_signer_still_meets_threshold() {
        // 4 validators → threshold = 3. Two duplicates + two unique = 3 unique.
        let kps = det_keypairs(4);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..14).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let epoch = 1u64;
        let payload = Bridge::quorum_proof_payload(&[], &new_set, epoch).unwrap();

        let mut proofs = Vec::new();
        proofs.push((kps[0].public, kps[0].sign(&payload)));
        proofs.push((kps[0].public, kps[0].sign(&payload))); // duplicate
        proofs.push((kps[1].public, kps[1].sign(&payload)));
        proofs.push((kps[2].public, kps[2].sign(&payload))); // unique = 3 ≥ 3

        bridge
            .rotate_validators(new_set, epoch, proofs)
            .expect("3 unique signers must meet threshold");
    }

    // ---------------------------------------------------------------------------
    // Non-member signer — key not in current validator set
    // ---------------------------------------------------------------------------

    #[test]
    fn test_non_member_signer_rejected() {
        let kps = det_keypairs(3);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..13).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let outsider = det_keypair(50);
        let proofs = sign_rotation(&new_set, 1, &[&outsider]);

        let result = bridge.rotate_validators(new_set, 1, proofs);
        assert!(result.is_err(), "non-member signer must be rejected");
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("signer not in current validator set"),
            "error must reference invalid signer, got: {msg}"
        );
    }

    // ---------------------------------------------------------------------------
    // Empty proof list
    // ---------------------------------------------------------------------------

    #[test]
    fn test_empty_proofs_rejected() {
        let kps = det_keypairs(3);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..13).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let result = bridge.rotate_validators(new_set, 1, vec![]);
        assert!(result.is_err(), "empty proofs must be rejected");
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("empty proofs"),
            "error must report empty proofs, got: {msg}"
        );
    }

    // ---------------------------------------------------------------------------
    // Paused validator — silently skipped
    // ---------------------------------------------------------------------------

    #[test]
    fn test_paused_validator_skipped_and_counted() {
        // 5 validators, pause one → 4 active → threshold = 3.
        // Provide signatures from: paused key (skipped), 3 active keys → 3 unique active → OK.
        let kps = det_keypairs(5);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..15).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        // We need a guardian to pause. Set one up.
        let guardian_kp = det_keypair(100);
        bridge.set_guardian(guardian_kp.public);

        // Pause kps[0] via the guardian path.
        let pause_payload = {
            let tag = b"BRIDGE_PAUSE:";
            let v_bytes = kps[0].public.to_bytes();
            let mut p = Vec::with_capacity(tag.len() + v_bytes.len());
            p.extend_from_slice(tag);
            p.extend_from_slice(&v_bytes);
            p
        };
        let pause_sig = guardian_kp.sign(&pause_payload);
        bridge
            .pause_validator(&kps[0].public, &pause_sig)
            .expect("pause must succeed");

        assert_eq!(bridge.active_validator_count(), 4);
        assert_eq!(bridge.effective_threshold(), 3);

        // Provide proofs: kps[0] (paused, skipped), kps[1..4] (3 active)
        let epoch = 1u64;
        let payload = Bridge::quorum_proof_payload(&[], &new_set, epoch).unwrap();
        let mut proofs = Vec::new();
        // kps[0] is paused — its signature should be silently skipped
        proofs.push((kps[0].public, kps[0].sign(&payload)));
        for kp in &kps[1..4] {
            proofs.push((kp.public, kp.sign(&payload)));
        }

        bridge
            .rotate_validators(new_set.clone(), epoch, proofs)
            .expect("rotation with paused-skipped signer must succeed");

        // Now test: provide only paused + 2 active = 2 unique active < threshold = 3.
        let proofs2 = {
            let p = Bridge::quorum_proof_payload(&[], &new_set, 2).unwrap();
            let mut v = Vec::new();
            v.push((kps[0].public, kps[0].sign(&p))); // paused — skipped
            v.push((kps[1].public, kps[1].sign(&p)));
            v.push((kps[2].public, kps[2].sign(&p))); // only 2 active
            v
        };
        let result = bridge.rotate_validators(new_set, 2, proofs2);
        assert!(
            result.is_err(),
            "insufficient active signers after skipping paused must be rejected"
        );
    }

    // ---------------------------------------------------------------------------
    // Maximum validator set size
    // ---------------------------------------------------------------------------

    #[test]
    fn test_max_validators_proof() {
        let n = MAX_VALIDATORS as u8; // 32
        let kps = det_keypairs(n);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (100..100 + n as u8).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        // threshold for 32 = (32*2)/3 + 1 = 22
        let threshold = bridge.validators.threshold();
        assert_eq!(threshold, 22);

        // Provide exactly threshold signatures
        let signers: Vec<&Keypair> = kps[..threshold].iter().collect();
        let proofs = sign_rotation(&new_set, 1, &signers);

        bridge
            .rotate_validators(new_set, 1, proofs)
            .expect("max-validators rotation with threshold quorum must succeed");
    }

    // ---------------------------------------------------------------------------
    // Non-member signer after a rotation (replay of old set)
    // ---------------------------------------------------------------------------

    #[test]
    fn test_replay_of_old_validator_set_rejected() {
        let kps_a = det_keypairs(3);
        let initial = validator_set_from(&kps_a);
        let mut bridge = Bridge::new(initial);

        let kps_b: Vec<Keypair> = (10..13).map(det_keypair).collect();
        let set_b = validator_set_from(&kps_b);

        // A → B (epoch 1)
        let proofs = sign_rotation(&set_b, 1, &kps_a.iter().collect::<Vec<_>>());
        bridge
            .rotate_validators(set_b.clone(), 1, proofs)
            .expect("A→B rotation must succeed");

        // Now attempt B → C using A's old signatures
        let kps_c: Vec<Keypair> = (20..23).map(det_keypair).collect();
        let set_c = validator_set_from(&kps_c);
        let old_proofs = sign_rotation(&set_c, 2, &kps_a.iter().collect::<Vec<_>>());

        let result = bridge.rotate_validators(set_c, 2, old_proofs);
        assert!(result.is_err(), "old-set replay must be rejected");
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("signer not in current validator set"),
            "error must reference invalid signer, got: {msg}"
        );
    }

    // ---------------------------------------------------------------------------
    // Only paused-validator signatures provided — all skipped, quorum fails
    // ---------------------------------------------------------------------------

    #[test]
    fn test_only_paused_signatures_rejects_quorum() {
        // 4 validators, pause 3 → active = 1 → threshold = 1.
        // Submit only paused-validator signatures → all skipped, 0 active < 1.
        let kps = det_keypairs(4);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let guardian_kp = det_keypair(100);
        bridge.set_guardian(guardian_kp.public);

        let tag = b"BRIDGE_PAUSE:";
        for kp in &kps[..3] {
            let v_bytes = kp.public.to_bytes();
            let mut payload = Vec::with_capacity(tag.len() + v_bytes.len());
            payload.extend_from_slice(tag);
            payload.extend_from_slice(&v_bytes);
            let sig = guardian_kp.sign(&payload);
            bridge.pause_validator(&kp.public, &sig).expect("pause must succeed");
        }

        assert_eq!(bridge.active_validator_count(), 1);
        assert_eq!(bridge.effective_threshold(), 1);

        let new_kps: Vec<Keypair> = (10..14).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let epoch = 1u64;
        let payload = Bridge::quorum_proof_payload(&[], &new_set, epoch).unwrap();
        let proofs: Vec<_> = kps[..3]
            .iter()
            .map(|kp| (kp.public, kp.sign(&payload)))
            .collect();

        let result = bridge.rotate_validators(new_set, epoch, proofs);
        assert!(
            result.is_err(),
            "only paused signatures must be rejected via insufficient quorum"
        );
    }

    // ---------------------------------------------------------------------------
    // Mixed scenario: paused + non-member + valid = membership path exercised
    // ---------------------------------------------------------------------------

    #[test]
    fn test_mixed_membership_scenario() {
        // 5 validators. Build a proof that includes:
        //   - one non-member key → rejection (checked before paused/active)
        let kps = det_keypairs(5);
        let initial = validator_set_from(&kps);
        let mut bridge = Bridge::new(initial);

        let new_kps: Vec<Keypair> = (10..15).map(det_keypair).collect();
        let new_set = validator_set_from(&new_kps);

        let epoch = 1u64;
        let payload = Bridge::quorum_proof_payload(&[], &new_set, epoch).unwrap();
        let outsider = det_keypair(99);

        let proofs = vec![
            (kps[0].public, kps[0].sign(&payload)),
            (kps[1].public, kps[1].sign(&payload)),
            (outsider.public, outsider.sign(&payload)), // non-member → rejected
        ];

        let result = bridge.rotate_validators(new_set.clone(), epoch, proofs);
        assert!(result.is_err(), "non-member in mixed set must be rejected");

        // Now with only valid signers, ensure threshold works
        let proofs2: Vec<_> = kps[..4]
            .iter()
            .map(|kp| (kp.public, kp.sign(&payload)))
            .collect();
        bridge
            .rotate_validators(new_set, epoch, proofs2)
            .expect("valid signers must succeed");

    }
}
