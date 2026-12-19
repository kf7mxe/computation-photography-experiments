package com.kf7mxe.prescent.sdk

import com.lightningkite.lightningserver.typed.RequestMetadata

interface Api {
	fun withMetadata(block: suspend RequestMetadata.() -> Unit): Api
	@Deprecated("Use withMetadata, which can also keep or remove existing metadata", ReplaceWith("withMetadata { clear(); for ((name, value) in calculator()) append(name, value) }"))
	fun withHeaderCalculator(calculator: suspend () -> List<Pair<String, String>>): Api =
		withMetadata { clear(); for ((name, value) in calculator()) append(name, value) }

	val appRelease: com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.kf7mxe.prescent.AppRelease, com.kf7mxe.prescent.AppRelease.ID>

	interface FcmTokenApi : com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.kf7mxe.prescent.FcmToken, com.kf7mxe.prescent.FcmToken.ID> {
		/**
		 * Register Token
		 * 
		 * 
		 * **Auth Requirements:** User with root access
		 * */
		suspend fun registerToken(input: com.kf7mxe.prescent.FcmToken.ID): com.lightningkite.services.database.EntryChange<com.kf7mxe.prescent.FcmToken>
		/**
		 * Test In-App Notifications
		 * 
		 * 
		 * **Auth Requirements:** User with root access
		 * */
		suspend fun testInAppNotifications(id: com.kf7mxe.prescent.FcmToken.ID): kotlin.String
		/**
		 * Clear Token
		 * 
		 * 
		 * **Auth Requirements:** User with root access
		 * */
		suspend fun clearToken(id: com.kf7mxe.prescent.FcmToken.ID): kotlin.Boolean
	}
	val fcmToken: FcmTokenApi

	val globalUpload: com.lightningkite.lightningserver.files.ClientFileUploadEndpoints

	val membership: com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.kf7mxe.prescent.Membership, com.kf7mxe.prescent.Membership.ID>

	interface MetaApi {
		/**
		 * Get Server Health
		 * 
		 * Gets the current status of the server
		 * 
		 * **Auth Requirements:** No Requirements
		 * */
		suspend fun getServerHealth(): com.lightningkite.lightningserver.typed.ServerHealth
		/**
		 * Bulk Request
		 * 
		 * Performs multiple requests at once, returning the results in the same order.
		 * 
		 * **Auth Requirements:** No Requirements
		 * */
		suspend fun bulkRequest(input: Map<String, com.lightningkite.lightningserver.typed.BulkRequest>): Map<String, com.lightningkite.lightningserver.typed.BulkResponse>
	}
	val meta: MetaApi

	val organization: com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.kf7mxe.prescent.Organization, com.kf7mxe.prescent.Organization.ID>

	val user: com.lightningkite.lightningserver.typed.ClientModelRestEndpointsAndUpdatesWebSocket<com.kf7mxe.prescent.User, com.kf7mxe.prescent.User.ID>

	interface UserAuthApi : com.lightningkite.lightningserver.sessions.proofs.AuthClientEndpoints<com.kf7mxe.prescent.User, com.kf7mxe.prescent.User.ID>, com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.lightningkite.lightningserver.sessions.Session<com.kf7mxe.prescent.User, com.kf7mxe.prescent.User.ID>, kotlin.uuid.Uuid> {

		val backupCode: com.lightningkite.lightningserver.sessions.proofs.ProofClientEndpoints.BackupCode

		interface EmailApi : com.lightningkite.lightningserver.sessions.proofs.ProofClientEndpoints.Email {
			/**
			 * Verify New Email
			 * 
			 * Sends a verification passcode to a new email.
			 * 
			 * **Auth Requirements:** User with root access
			 * */
			suspend fun verifyNewEmail(input: com.lightningkite.services.data.EmailAddress): kotlin.String
		}
		val email: EmailApi

		interface PasswordProof : com.lightningkite.lightningserver.sessions.proofs.ProofClientEndpoints.Password, com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.lightningkite.lightningserver.sessions.PasswordSecret, kotlin.uuid.Uuid> {
		}
		val password: PasswordProof

		interface TimeBasedOTPProof : com.lightningkite.lightningserver.sessions.proofs.ProofClientEndpoints.TimeBasedOTP, com.lightningkite.lightningserver.typed.ClientModelRestEndpoints<com.lightningkite.lightningserver.sessions.TotpSecret, kotlin.uuid.Uuid> {
		}
		val totp: TimeBasedOTPProof
	}
	val userAuth: UserAuthApi
}
